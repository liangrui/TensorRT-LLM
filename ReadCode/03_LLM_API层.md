# 03 - LLM API 层

> 本文是 TensorRT-LLM 代码深度分析系列的第 3 篇，主题为 **LLM API 层**（用户入口、参数体系、模型加载）。采用"总—分—总"结构：先概述本层定位，再逐节剖析 LLM 类、配置体系、模型加载、采样参数与异步流式等关键模块，最后归纳使用要点与实战案例。
>
> 对应代码区域：[`tensorrt_llm/llmapi/`](file:///workspace/tensorrt_llm/llmapi/)、[`tensorrt_llm/sampling_params.py`](file:///workspace/tensorrt_llm/sampling_params.py)。

---

## 一、LLM API 层定位（总）

LLM API 层是用户与 TensorRT-LLM 推理引擎之间的"门面"。它把"加载模型 → 构造请求 → 调度执行 → 流式返回"这一完整链路抽象成少数几个 Python 类与方法，屏蔽了下层 PyTorch / AutoDeploy / TensorRT 三套后端的差异、分布式通信细节以及 C++ 运行时接口。

其核心职责可概括为四点：

1. **统一入口**：[`LLM`](file:///workspace/tensorrt_llm/llmapi/llm.py#L1892-1918) 是面向用户的总入口，仅需一个 HF 模型名或本地路径即可启动推理；用户无需感知后端选择、引擎构建、MPI/Ray 编排等内部步骤。
2. **参数体系**：以 Pydantic 为基础的 [`BaseLlmArgs`](file:///workspace/tensorrt_llm/llmapi/llm_args.py#L3721-3722) / [`TorchLlmArgs`](file:///workspace/tensorrt_llm/llmapi/llm_args.py#L4734) / [`TrtLlmArgs`](file:///workspace/tensorrt_llm/llmapi/llm_args.py#L4236) 三层配置类，承担参数声明、默认值、跨字段校验、与 C++ Pybind 配置互转等职责。
3. **模型加载**：[`ModelLoader`](file:///workspace/tensorrt_llm/llmapi/llm_utils.py#L107-119) / [`CachedModelLoader`](file:///workspace/tensorrt_llm/llmapi/llm_utils.py#L724-738) 负责下载 HF 模型、构建/复用引擎、自动路由到 [`automodel`](file:///workspace/tensorrt_llm/models/automodel.py) 注册表。
4. **请求编排**：[`generate`](file:///workspace/tensorrt_llm/llmapi/llm.py#L492-594) / [`generate_async`](file:///workspace/tensorrt_llm/llmapi/llm.py#L597-712) 负责预处理 prompt、装配 [`SamplingParams`](file:///workspace/tensorrt_llm/sampling_params.py#L172-258)、提交给 `GenerationExecutor`、把底层 `GenerationResult` 包装成 [`RequestOutput`](file:///workspace/tensorrt_llm/llmapi/llm.py#L60-110)。

```mermaid
graph TB
    User["用户代码"]
    LLM["LLM 类<br/>(llm.py)"]
    Args["配置体系<br/>BaseLlmArgs/TorchLlmArgs/TrtLlmArgs"]
    Loader["模型加载<br/>ModelLoader/CachedModelLoader"]
    SP["SamplingParams<br/>采样与引导解码"]
    Exec["GenerationExecutor<br/>(执行器层)"]
    Backends["后端<br/>PyTorch / AutoDeploy / TensorRT"]

    User -->|"LLM(model=...)"| LLM
    LLM -->|"解析 kwargs"| Args
    LLM -->|"_build_model()"| Loader
    LLM -->|"generate_async()"| SP
    SP --> Exec
    LLM --> Exec
    Exec --> Backends
    Loader -->|"automodel 路由"| Backends
```

**图示说明**：上图展示 LLM API 层在调用链中的"枢纽"地位。用户只与 `LLM` 类交互；`LLM` 在构造期把参数交给 Args 体系、把模型交给 Loader，运行期把请求交给 Executor；后端差异被压缩在 `backend` 字段与 `PybindMirror` 转换层之后。下一篇"执行器与调度层"将深入 `GenerationExecutor` 内部。

公共导出在 [`llmapi/__init__.py`](file:///workspace/tensorrt_llm/llmapi/__init__.py#L1-97) 中集中声明，用户最常用的写法是 `from tensorrt_llm import LLM, SamplingParams`，进阶用法则从 `tensorrt_llm.llmapi` 导入 `KvCacheConfig`、`Eagle3DecodingConfig`、`GuidedDecodingParams` 等配套类。

---

## 二、LLM 类核心方法（分）

### 2.1 类继承结构

`LLM` 并非一个孤立的大类，而是按后端拆分的"继承链 + 工厂"组合：

```mermaid
classDiagram
    class BaseLLM {
        +generate(inputs, sampling_params) RequestOutput
        +generate_async(inputs, sampling_params, streaming) RequestOutput
        +encode(inputs) EncoderOutput
        -_build_model()
        -_preprocess(inputs, sampling_params)
        -_prepare_sampling_params(sp)
    }
    class _TorchLLM {
        -_build_model()
    }
    class _TrtLLM {
        +save(engine_dir)
        -_build_model()
    }
    class LLM {
        +__init__(model, tokenizer, ...)
    }
    BaseLLM <|-- _TorchLLM
    BaseLLM <|-- _TrtLLM
    _TorchLLM <|-- LLM
```

**图示说明**：`BaseLLM`（[llm.py:237](file:///workspace/tensorrt_llm/llmapi/llm.py#L237)）承载所有公共逻辑——构造、`generate`、`generate_async`、`encode`、`_preprocess`、`_prepare_sampling_params`。`_TorchLLM`（[llm.py:1721](file:///workspace/tensorrt_llm/llmapi/llm.py#L1721)）和 `_TrtLLM`（[llm.py:1528](file:///workspace/tensorrt_llm/llmapi/llm.py#L1528)）分别重写 `_build_model()` 来对接 PyTorch 与 TensorRT 后端。最终对外的 `LLM`（[llm.py:1892](file:///workspace/tensorrt_llm/llmapi/llm.py#L1892)）继承自 `_TorchLLM`，因为 PyTorch 是默认后端。后端选择不在类层次里切换，而是在 [`BaseLLM.__init__`](file:///workspace/tensorrt_llm/llmapi/llm.py#L241-312) 内根据 `kwargs["backend"]` 选择 `llm_args_cls`：

```python
# llm.py:266-283（节选）
backend = kwargs.get('backend', None)
if backend == "pytorch":
    llm_args_cls = TorchLlmArgs
elif backend == '_autodeploy':
    from .._torch.auto_deploy.llm_args import LlmArgs as AutoDeployLlmArgs
    llm_args_cls = AutoDeployLlmArgs
else:
    llm_args_cls = TrtLlmArgs
```

### 2.2 构造函数

[`BaseLLM.__init__`](file:///workspace/tensorrt_llm/llmapi/llm.py#L241-401) 接收一个固定的位置参数集合（`model`、`tokenizer`、`tensor_parallel_size` 等）加 `**kwargs`，整体流程为：

1. **参数解析**：根据 `backend` 选定 Args 类，校验 `kwargs` 中所有键都是该类的合法字段，否则直接抛 `ValueError`；随后用 `llm_args_cls(model=..., **kwargs)` 实例化 Pydantic 配置对象 `self.args`。
2. **MPI 编排**：当 `parallel_config.is_multi_gpu` 时启动 `MpiPoolSession`（或外部预派生的 `MpiCommSession`），后续模型构建会在所有 rank 上同步执行。
3. **模型构建**：调用 `_build_model()`，由具体子类实现。`BaseLLM._build_model`（[llm.py:1402-1408](file:///workspace/tensorrt_llm/llmapi/llm.py#L1402-1408)）统一委托给 `CachedModelLoader`：

```python
# llm.py:1402-1408
def _build_model(self):
    model_loader = CachedModelLoader(self.args,
                                     mpi_session=self.mpi_session,
                                     workspace=self._workspace,
                                     llm_build_stats=weakref.proxy(
                                         self.llm_build_stats))
    self._engine_dir, self._hf_model_dir = model_loader()
```

4. **生命周期管理**：注册 `atexit` 与 `exception_handler` 钩子，确保进程退出或异常时 `shutdown()` 被调用，关闭 Executor 与 MPI 会话。`LLM` 不可 pickle（`__getstate__` 主动抛错），因为它持有 GPU/IPC 资源。

### 2.3 generate 同步批处理

[`generate`](file:///workspace/tensorrt_llm/llmapi/llm.py#L492-594) 是同步、可批量、可带进度条的入口。它的实现策略非常优雅——把"批量"转成"多个异步 Future 的同步等待"：

```python
# llm.py:567-594（节选）
futures = []
for i, request_input in enumerate(request_inputs_list):
    future = self.generate_async(
        request_input,
        sampling_params=self._item_at(sampling_params, i),
        lora_request=self._item_at(lora_request, i),
        ...
        streaming=False,
    )
    futures.append(future)

for future in tqdm(futures, desc="Processed requests",
                   dynamic_ncols=True, disable=not use_tqdm):
    future.result()
```

关键设计：所有"批量展开"逻辑都在 [`_item_at`](file:///workspace/tensorrt_llm/llmapi/llm.py#L445-457) 与 `_is_unbatched_inputs` 中完成——单条 prompt 与 prompt 列表、单个 sampling_params 与列表都被统一成"逐请求"调用 `generate_async`。这样：
- 后端只需要实现"单请求异步"语义；
- 批量调度、连续批处理完全由下层 `GenerationExecutor` 负责；
- 用户传入的 `lora_request`、`priority`、`scheduling_params` 等可逐请求不同。

### 2.4 generate_async 与流式

[`generate_async`](file:///workspace/tensorrt_llm/llmapi/llm.py#L597-712) 是真正的核心。它的关键步骤：

1. **采样参数装配**：`_prepare_sampling_params`（[llm.py:1265-1302](file:///workspace/tensorrt_llm/llmapi/llm.py#L1265-1302)）负责用 tokenizer/HF config 补全 `end_id`/`pad_id`、注入 BART 强制 token logits processor、注入 thinking budget processor、为 TRT 后端自动开启 `return_context_logits` 等。
2. **预处理**：`_preprocess`（[llm.py:714-728](file:///workspace/tensorrt_llm/llmapi/llm.py#L714-728)）做 tokenization、多模态参数构造、encoder 输入处理；返回 `(prompt_token_ids, prompt, query_token_ids, multimodal_params, encoder_input_token_ids)`。如果用户传入的是 [`PreprocessedInputs`](file:///workspace/tensorrt_llm/llmapi/llm.py#L224-234)（已预处理的结构体），则跳过此步——这是高吞吐场景下避免重复 tokenize 的优化点。
3. **提交执行器**：调用 `self._executor.generate_async(...)` 拿到底层 `GenerationResult`。
4. **包装返回**：`RequestOutput._from_generation_result`（[llm.py:80-96](file:///workspace/tensorrt_llm/llmapi/llm.py#L80-96)）把 `GenerationResult` 的属性拷贝过来，并附上 `tokenizer` 与可选的 `post_processor_hook`，让用户能在结果对象上直接读取 `outputs[0].text`。

`streaming=True` 时返回的 `RequestOutput` 同时是一个 `AsyncIterable`——每次迭代产出当前累计的文本片段。这依赖下层 `GenerationResult._streaming` 机制，详见第六节。

---

## 三、配置体系（分）

### 3.1 三层 Args 类

配置体系是 LLM API 层最"重"的部分，全部位于 [`llm_args.py`](file:///workspace/tensorrt_llm/llmapi/llm_args.py)（5700+ 行）。其继承关系与字段归属如下：

```mermaid
classDiagram
    class StrictBaseModel {
        <<Pydantic 基类>>
    }
    class BaseLlmArgs {
        +model: str|Path
        +tokenizer
        +tensor_parallel_size: int
        +dtype: str
        +kv_cache_config: KvCacheConfig
        +scheduler_config: SchedulerConfig
        +speculative_config
        +backend: Optional[str]
        +parallel_config
        +from_yaml(path)
    }
    class TorchLlmArgs {
        +attn_backend: str
        +cuda_graph_config
        +moe_config
        +multimodal_config
        +torch_compile_config
        +stream_interval
        +backend: Literal["pytorch"]
    }
    class TrtLlmArgs {
        +build_config: BuildConfig
        +quant_config: QuantConfig
        +calib_config: CalibConfig
        +enable_build_cache
        +batching_type
        +workspace
    }
    StrictBaseModel <|-- BaseLlmArgs
    BaseLlmArgs <|-- TorchLlmArgs
    BaseLlmArgs <|-- TrtLlmArgs
```

**图示说明**：[`BaseLlmArgs`](file:///workspace/tensorrt_llm/llmapi/llm_args.py#L3721-3722) 是公共基类，承载所有与后端无关的字段——`model`、`tokenizer`、并行配置、`kv_cache_config`、`scheduler_config`、`speculative_config`、`lora_config`、`telemetry_config` 等。两个子类各自补充后端专属字段：

- [`TorchLlmArgs`](file:///workspace/tensorrt_llm/llmapi/llm_args.py#L4734) 增加 `attn_backend`（默认 `TRTLLM`，可选 `FLASHINFER`/`FLASHATTENTION`）、`cuda_graph_config`、`moe_config`、`torch_compile_config`、`stream_interval` 等 PyTorch 运行时调优项；它把 `backend` 字段固定为 `Literal["pytorch"]`（[llm_args.py:5136-5140](file:///workspace/tensorrt_llm/llmapi/llm_args.py#L5136-5140)）。
- [`TrtLlmArgs`](file:///workspace/tensorrt_llm/llmapi/llm_args.py#L4236) 增加 `build_config`、`quant_config`、`calib_config`、`enable_build_cache`、`workspace` 等 TensorRT 引擎构建相关字段。

注意 `LlmArgs` 实际上只是 `TorchLlmArgs` 的别名（[llm_args.py:5767](file:///workspace/tensorrt_llm/llmapi/llm_args.py#L5767)），因为 PyTorch 是默认且推荐后端；TensorRT 后端已被标记为 Legacy。

### 3.2 Pydantic 校验机制

整套配置基于 Pydantic v2 + 一个自定义的 [`StrictBaseModel`](file:///workspace/tensorrt_llm/llmapi/utils.py)，遵循 `CODING_GUIDELINES.md` 的"用户面配置类必须用 Pydantic"约束。关键机制：

1. **`extra="forbid"`**：`BaseLlmArgs.model_config` 设置 `extra="forbid"`（[llm_args.py:3723](file:///workspace/tensorrt_llm/llmapi/llm_args.py#L3723)），拼写错误的字段会直接报错，而不是被静默吞掉。
2. **自定义 `Field` 包装器**（[llm_args.py:97-162](file:///workspace/tensorrt_llm/llmapi/llm_args.py#L97-162)）：在原生 Pydantic `Field` 之上扩展了 `status`（`prototype`/`beta`/`deprecated`）与 `telemetry` 元数据，写入 `json_schema_extra`。这样 API 文档生成器与遥测采集器都能识别字段稳定性等级。
3. **`model_validator(mode="after")`**：跨字段校验在模型实例化完成后执行。典型例子如 `TrtLlmArgs.init_build_config`（[llm_args.py:4294-4311](file:///workspace/tensorrt_llm/llmapi/llm_args.py#L4294-4311)）——若用户没传 `build_config`，则根据 `max_batch_size`/`max_num_tokens` 等推导出默认 `BuildConfig`；`validate_speculative_config`（[llm_args.py:4336-4401](file:///workspace/tensorrt_llm/llmapi/llm_args.py#L4336-4401)）把 `speculative_config` 翻译成底层 `DecodingConfig` 与 `build_config.speculative_decoding_mode`。
4. **`field_validator`**：单字段校验，例如 `validate_dtype`（[llm_args.py:4060-4068](file:///workspace/tensorrt_llm/llmapi/llm_args.py#L4060-4068)）会检查 GPU SM 版本——SM 80 以下不支持 bfloat16。
5. **`PybindMirror`**（[llm_args.py:2793](file:///workspace/tensorrt_llm/llmapi/llm_args.py#L2793)）：所有需要转成 C++ Pybind 类型的配置（`SchedulerConfig`、`KvCacheConfig`、`CacheTransceiverConfig` 等）都继承它，提供 `_to_pybind()` / `maybe_to_pybind()` 方法，在 `_TrtLLM._build_model` 里被统一调用以填充 `tllm.ExecutorConfig`。

### 3.3 模型特定默认值与 YAML 合并

模型架构不同，最优默认也不同（例如 DeepSeek-V3 用 MLA 注意力、Llama4 用 min-latency 模式）。这套"模型 → 默认值"映射在 `_torch/model_config.py` 与 `llm_utils.py` 中按架构名分发；`ModelLoader` 在加载 HF config 后会通过 `_update_from_hf_quant_config` 等方法把 HF 量化配置同步到 `args.quant_config`。

针对 CLI/YAML 双通道，[`update_llm_args_with_extra_dict`](file:///workspace/tensorrt_llm/llmapi/llm_args.py#L5577-5630) 实现了"深合并"语义：

- `kv_cache_config`、`telemetry_config` 等嵌套结构走 deep merge，避免 YAML 中的部分覆盖直接替换完整结构；
- 当 CLI 显式指定了某个标志（`explicit_cli_keys`），CLI 值覆盖 YAML；
- 否则 YAML 优先于 CLI 默认值。

这套机制是 `trtllm-serve`、`trtllm-bench` 等命令能同时支持命令行参数与 `--config config.yaml` 的基础。

---

## 四、模型加载流程（分）

### 4.1 加载序列图

模型加载是构造期最复杂的一环，涉及下载、构建、缓存、多 rank 同步：

```mermaid
sequenceDiagram
    participant LLM as LLM.__init__
    participant CML as CachedModelLoader
    participant ML as ModelLoader
    participant HF as HuggingFace Hub
    participant Auto as AutoConfig/AutoModelForCausalLM
    participant Cache as BuildCache
    participant Exec as GenerationExecutor.create

    LLM->>CML: CachedModelLoader(args, mpi_session)
    LLM->>CML: __call__()
    alt backend in (pytorch, _autodeploy)
        CML->>HF: download_hf_model(model_name, revision)
        CML->>ML: _update_from_hf_quant_config()
        CML-->>LLM: (engine_dir=None, hf_model_dir)
    else backend == None (TRT)
        alt model_format == TLLM_ENGINE
            CML-->>LLM: (Path(model), None)
        else
            CML->>HF: download_hf_pretrained_config()
            alt build_cache_enabled 且 命中
                Cache-->>CML: 复用已缓存引擎路径
                CML-->>LLM: (cached_engine_dir, hf_model_dir)
            else 未命中/无缓存
                CML->>ML: ModelLoader(args)
                ML->>Auto: AutoConfig.from_hugging_face()
                ML->>Auto: AutoModelForCausalLM.from_pretrained()
                ML->>ML: build() 构建引擎
                ML-->>CML: runtime_context
                CML->>Cache: 保存引擎到缓存目录
                CML-->>LLM: (engine_dir, hf_model_dir)
            end
        end
    end
    LLM->>LLM: _try_load_tokenizer() / _try_load_hf_model_config()
    LLM->>Exec: executor_cls.create(engine_dir, executor_config, ...)
```

**图示说明**：序列图按后端分两条主路径。**PyTorch/AutoDeploy 路径**只下载 HF 模型目录，把"构建"延迟到 Executor 内部（PyExecutor 直接加载 HF 权重，不走 TensorRT 引擎构建）。**TensorRT 路径**则要先经过 `ModelLoader` 把 HF 权重转成 TRT 引擎，构建产物可被 `BuildCache` 复用——下次同配置启动时直接命中缓存路径，跳过耗时的 `build()`。两条路径最终都返回 `(engine_dir, hf_model_dir)` 元组给 `LLM`，后者再用 `hf_model_dir` 加载 tokenizer 与 generation config。

### 4.2 ModelLoader 与构建流水线

[`ModelLoader`](file:///workspace/tensorrt_llm/llmapi/llm_utils.py#L107-287) 是 TRT 后端专属的"单 GPU 构建器"。其核心是 `_gather_build_steps`（[llm_utils.py:149-184](file:///workspace/tensorrt_llm/llmapi/llm_utils.py#L149-184)）——根据 `model_format` 把构建拆成有序步骤：

| `model_format` | 步骤序列 |
|----------------|----------|
| `HF`（默认） | 下载 HF → 加载到内存 → 构建 TRT 引擎 |
| `TLLM_CKPT` | 加载 TRT 检查点 → 构建 TRT 引擎 |
| `TLLM_ENGINE` | 直接返回路径，无构建 |

每一步都被 `BuildPipeline`（[llm_utils.py:186-248](file:///workspace/tensorrt_llm/llmapi/llm_utils.py#L186-248)）包装，统一记录耗时到 `LlmBuildStats.build_steps_info`，并通过 `tqdm` 显示进度。

### 4.3 CachedModelLoader 与缓存

[`CachedModelLoader`](file:///workspace/tensorrt_llm/llmapi/llm_utils.py#L724-841) 是 `LLM._build_model` 的直接调用对象，它在 `ModelLoader` 之上加了三层能力：

1. **多 GPU 同步**：通过 `_submit_to_all_workers`（[llm_utils.py:750-759](file:///workspace/tensorrt_llm/llmapi/llm_utils.py#L750-759)）把构建任务提交到 `MpiSession` 的所有 rank，确保每个 GPU 上都有引擎副本。
2. **HF 模型下载**：`_download_hf_model_if_needed` 复用所有 worker 中第一个非空下载结果，避免重复下载。
3. **构建缓存**：`_get_engine_cache_stage`（[llm_utils.py:862-893](file:///workspace/tensorrt_llm/llmapi/llm_utils.py#L862-893)）以 `build_config + parallel_config + pretrained_config + quant_config` 的序列化哈希作为缓存键；命中时直接复用磁盘上的引擎目录，未命中则构建并写入。

AutoDeploy 后端不走 `ModelLoader`——`CachedModelLoader.__call__` 在 `backend == "_autodeploy"` 时直接返回 `(None, "")`（[llm_utils.py:791-793](file:///workspace/tensorrt_llm/llmapi/llm_utils.py#L791-793)），把模型加载完全交给 AutoDeploy 自己的 shim 层。

### 4.4 automodel 路由

当 `ModelLoader` 拿到 HF `config.json` 后，会通过 [`AutoConfig.from_hugging_face`](file:///workspace/tensorrt_llm/models/automodel.py) 解析 `architectures` 字段（如 `["LlamaForCausalLM"]`），从 `MODEL_MAP` 注册表里查到对应的 `PretrainedConfig` 子类与 `ForCausalLM` 实现类。这是 TensorRT-LLM "即插即用"支持上百种模型的关键——用户只需给一个 HF 模型名，系统能自动选对模型实现、应用模型特定默认值、选择正确的 attention backend。

---

## 五、SamplingParams 体系（分）

### 5.1 字段全景

[`SamplingParams`](file:///workspace/tensorrt_llm/sampling_params.py#L172-258) 是用户控制生成行为的总开关，使用 `@dataclass(slots=True, kw_only=True)` 定义，字段覆盖五大类语义：

| 类别 | 代表字段 | 说明 |
|------|----------|------|
| 停止条件 | `end_id`、`pad_id`、`stop`、`stop_token_ids`、`max_tokens`、`min_tokens`、`ignore_eos` | 控制何时结束生成 |
| 采样策略 | `temperature`、`top_k`、`top_p`、`min_p`、`seed` | 三者全 None → 贪心；任一非 None → 采样 |
| 多序列 | `n`、`best_of`、`use_beam_search`、`beam_search_diversity_rate` | `best_of >= n`；beam search 时 `best_of` 即 beam width |
| 惩罚 | `repetition_penalty`、`presence_penalty`、`frequency_penalty`、`no_repeat_ngram_size` | 控制重复与多样性 |
| 输出控制 | `logprobs`、`prompt_logprobs`、`return_context_logits`、`return_generation_logits`、`detokenize`、`skip_special_tokens` | 控制返回内容 |

此外还有三个"扩展点"：
- [`logits_processor`](file:///workspace/tensorrt_llm/sampling_params.py#L108-137)：用户自定义 logits 后处理回调，签名 `(req_id, logits, token_ids, stream_ptr, client_id) -> None`，原地修改 logits。
- [`guided_decoding`](file:///workspace/tensorrt_llm/sampling_params.py#L55-78)：`GuidedDecodingParams`，支持 `json`/`regex`/`grammar`/`json_object`/`structural_tag` 五种约束（互斥），由 `xgrammar` 或 `llguidance` 后端执行。
- `lookahead_config`、`thinking_token_budget`：分别用于 lookahead 解码与推理预算控制。

### 5.2 _setup：tokenizer 与 generation_config 注入

`SamplingParams` 是"用户视角的"对象；提交到 C++ 运行时之前需要补全若干隐含字段。这是由 [`_setup`](file:///workspace/tensorrt_llm/sampling_params.py#L458-498) 完成的：

```python
# sampling_params.py:458-498（节选）
def _setup(self, tokenizer, hf_model_config, generation_config, ...):
    if self.end_id is None:
        self.end_id = tokenizer.eos_token_id
        self.pad_id = tokenizer.pad_token_id or self.end_id
    if self.bad is not None:
        self._bad_word_ids = [_encode(tokenizer, s, ...) for s in strs]
    if self.stop is not None:
        self._stop_word_ids = [_encode(tokenizer, s, ...) for s in strs]
    if generation_config is not None and generation_config.eos_token_id is not None:
        # 把 generation_config 的 eos_token_id 合并到 stop_token_ids
        ...
```

调用链：`LLM._prepare_sampling_params`（[llm.py:1265-1302](file:///workspace/tensorrt_llm/llmapi/llm.py#L1265-1302)）→ `sampling_params._setup(self.tokenizer, self._hf_model_config, self._generation_config)`。这样用户只设 `temperature=0.8` 就能跑，不需要手动查 tokenizer 的 EOS。

### 5.3 与底层 SamplingConfig/OutputConfig 的映射

[`_get_sampling_config`](file:///workspace/tensorrt_llm/sampling_params.py#L542-572) 把 `SamplingParams` 翻译成 C++ `tllme.SamplingConfig`。映射规则在源码注释里写得很清楚：

```
|              |     LLM API     |    TRT-LLM Executor    |
| Beam search  | use_beam_search | beam_width > 1         |
| Beam search  | n               | num_return_sequences   |
| Beam search  | best_of         | beam_width             |
| Sampling     | use_beam_search | beam_width == 1        |
| Sampling     | n               | num_return_sequences   |
| Sampling     | best_of         | no corresponding param |
```

`best_of` 在采样模式下没有对应 C++ 字段，会在后处理阶段裁剪。同理 [`_get_output_config`](file:///workspace/tensorrt_llm/sampling_params.py#L574) 把 `logprobs`/`return_context_logits` 等映射到 `tllme.OutputConfig`。这种"用户面 vs. 运行时面"的双层设计是 LLM API 层屏蔽底层细节的关键。

---

## 六、异步与流式（分）

### 6.1 generate_async 的两种返回形态

`generate_async` 的返回值都是 `RequestOutput`，但根据 `streaming` 参数其行为不同：

| `streaming` | 行为 | 用法 |
|-------------|------|------|
| `False`（默认） | 返回的 `RequestOutput` 是一个 `await`-able 的 Future，`await` 后拿到完整结果 | 批量异步、`asyncio.gather` 并发 |
| `True` | 返回的 `RequestOutput` 同时是 `AsyncIterable[RequestOutput]`，每次迭代产出当前累计片段 | 流式聊天、SSE 推流 |

两种形态共享同一个类，因为 [`RequestOutput`](file:///workspace/tensorrt_llm/llmapi/llm.py#L60-110) 继承自 `DetokenizedGenerationResultBase, GenerationResult`，而 `GenerationResult` 在执行器层既实现 `__await__` 又实现 `__aiter__`。这种"Future + AsyncIterator"二合一的设计让 API 表面更小。

### 6.2 流式输出示例

[`examples/llm-api/llm_inference_async_streaming.py`](file:///workspace/examples/llm-api/llm_inference_async_streaming.py#L25-37) 是最小流式示例：

```python
# examples/llm-api/llm_inference_async_streaming.py:25-37
async def task(id: int, prompt: str):
    # streaming=True 启用流式生成
    async for output in llm.generate_async(prompt,
                                           sampling_params,
                                           streaming=True):
        print(f"Generation for prompt-{id}: {output.outputs[0].text!r}")

async def main():
    tasks = [task(id, prompt) for id, prompt in enumerate(prompts)]
    await asyncio.gather(*tasks)

asyncio.run(main())
```

每个 `output.outputs[0].text` 是"截至当前迭代"的完整文本（不是增量），由 `stream_interval`（`TorchLlmArgs.stream_interval`，默认 1）控制产出频率。多个 prompt 的 `task` 通过 `asyncio.gather` 并发，下层 Executor 的 in-flight batching 会把它们合并到同一 batch 中执行，从而获得远高于串行的吞吐。

### 6.3 非流式异步

[`examples/llm-api/llm_inference_async.py`](file:///workspace/examples/llm-api/llm_inference_async.py#L24-34) 展示了 `streaming=False` 的纯异步用法——`await llm.generate_async(prompt, sampling_params)` 直接拿到完整结果，配合 `asyncio.gather` 实现并发。这种写法适合后台批量推理、不需要打字机效果的场景。

---

## 七、使用指南（总）

### 7.1 最小可运行示例

```python
from tensorrt_llm import LLM, SamplingParams

llm = LLM(model="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=64)
for output in llm.generate(["Hello, my name is", "The capital of France is"],
                           sampling_params):
    print(output.prompt, "=>", output.outputs[0].text)
```

保存为 `demo.py` 后执行 `python demo.py`。首次运行会下载模型并构建引擎（PyTorch 后端无需引擎构建，启动较快）。

### 7.2 常用命令行

| 任务 | 命令 |
|------|------|
| 启动 OpenAI 兼容服务 | `trtllm-serve <hf_model> --port 8000` |
| 用 YAML 配置启动 | `trtllm-serve <hf_model> --config config.yaml` |
| 吞吐基准 | `trtllm-bench --model <hf_model> throughput --dataset <path>` |
| 多 GPU 张量并行 | `LLM(model=..., tensor_parallel_size=4)` |

### 7.3 调参小抄

- **吞吐优先**：开 `enable_chunked_prefill=True`、调大 `max_num_tokens`、用 `KvCacheConfig(free_gpu_memory_fraction=0.9)`。
- **延迟优先**：开 `cuda_graph_config`（PyTorch 后端）、`enable_early_first_token_response=True`、关 `enable_chunked_prefill`。
- **长上下文**：用 `context_parallel_size` 拆分长 prompt；KV 缓存放不下时启用 `kv_cache_compression_config`。
- **JSON 输出**：`LLM(..., guided_decoding_backend='xgrammar')` + `SamplingParams(guided_decoding=GuidedDecodingParams(json=schema))`。

---

## 八、实战案例（总）

### 8.1 案例 1：流式聊天（quickstart + async streaming）

来自 [`examples/llm-api/quickstart_example.py`](file:///workspace/examples/llm-api/quickstart_example.py#L1-32) 与 [`llm_inference_async_streaming.py`](file:///workspace/examples/llm-api/llm_inference_async_streaming.py#L1-64)。两个示例对照展示了"同步批处理"与"异步流式"两种风格：

```python
# quickstart_example.py —— 同步批量
llm = LLM(model="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
prompts = ["Hello, my name is", "The capital of France is", "The future of AI is"]
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)
for output in llm.generate(prompts, sampling_params):
    print(f"Prompt: {output.prompt!r}, Generated text: {output.outputs[0].text!r}")
```

要点：
1. 三个 prompt 一次性传入 `generate`，下层 Executor 自动做 in-flight batching；
2. `temperature=0.8 + top_p=0.95` 是通用的"略带创造性"采样配置；
3. 返回顺序与输入顺序一致，便于结果对齐。

### 8.2 案例 2：投机解码（speculative decoding）

来自 [`examples/llm-api/llm_speculative_decoding.py`](file:///workspace/examples/llm-api/llm_speculative_decoding.py#L18-71)。该示例展示了 MTP、EAGLE3、NGram 三种投机解码配置：

```python
# llm_speculative_decoding.py:34-50 —— EAGLE3
spec_config = Eagle3DecodingConfig(
    max_draft_len=3,
    speculative_model="yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
    eagle3_one_model=True)
kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.8)
llm = LLM(model="meta-llama/Llama-3.1-8B-Instruct",
          speculative_config=spec_config,
          kv_cache_config=kv_cache_config)
for prompt in prompts:
    response = llm.generate(prompt, SamplingParams(max_tokens=10))
    print(response.outputs[0].text)
```

要点：
1. `speculative_config` 在 `LLM` 构造期传入，触发 `validate_speculative_config` 把它翻译成底层 `DecodingConfig`；
2. 不同 `DecodingConfig` 子类（`Eagle3DecodingConfig`、`MTPDecodingConfig`、`NGramDecodingConfig`）通过 `supports_backend` 声明兼容后端——EAGLE3 仅 PyTorch，MTP 仅 PyTorch，部分类型在 TRT 后端会被显式拒绝（见 [llm_args.py:4366-4396](file:///workspace/tensorrt_llm/llmapi/llm_args.py#L4366-4396)）；
3. NGram 解码与 overlap scheduler 不兼容，需要显式 `disable_overlap_scheduler=True`。

### 8.3 案例 3：多 LoRA 适配器

来自 [`examples/llm-api/llm_multilora.py`](file:///workspace/examples/llm-api/llm_multilora.py#L32-61)。同一基础模型同时挂载多个 LoRA，按请求路由：

```python
# llm_multilora.py:32-58
lora_config = LoraConfig(lora_dir=[chatbot_lora_dir],
                         max_lora_rank=64, max_loras=3, max_cpu_loras=3)
llm = LLM(model="TinyLlama/TinyLlama-1.1B-Chat-v1.0", lora_config=lora_config)

for output in llm.generate(prompts,
                           lora_request=[
                               None,
                               LoRARequest("chatbot", 1, chatbot_lora_dir),
                               None,
                               LoRARequest("mental-health", 2, mental_health_lora_dir),
                               None,
                               LoRARequest("tarot", 3, tarot_lora_dir)
                           ]):
    ...
```

要点：
1. 构造期通过 `LoraConfig` 声明 LoRA 容量（`max_loras`、`max_cpu_loras`），引擎据此预分配 PEFT 缓存；
2. 运行期通过 `lora_request` 列表逐请求指定要激活的 LoRA（`None` 表示不使用 LoRA）；
3. `lora_request` 是"批量展开"参数——`generate` 内部用 `_item_at` 把它逐项分发给 `generate_async`，与 prompt 一一对应。

### 8.4 案例 4：JSON 引导解码

来自 [`examples/llm-api/llm_guided_decoding.py`](file:///workspace/examples/llm-api/llm_guided_decoding.py#L8-43)。强制模型输出符合给定 JSON Schema：

```python
# llm_guided_decoding.py:11-38
llm = LLM(model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
          guided_decoding_backend='xgrammar')
schema = '{"title":"WirelessAccessPoint","type":"object",...}'
output = llm.generate(prompt,
    sampling_params=SamplingParams(max_tokens=50,
        guided_decoding=GuidedDecodingParams(json=schema)))
```

要点：
1. `guided_decoding_backend` 在 `LLM` 构造期指定（`xgrammar` 或 `llguidance`）；
2. `GuidedDecodingParams` 在每次请求级别传入，五个字段（`json`/`regex`/`grammar`/`json_object`/`structural_tag`）互斥，由 `_validate` 强制只选一个；
3. 对比示例同 prompt 不带 guided 与带 guided 的输出，能直观看到 schema 约束效果。

### 8.5 案例 5：自定义 logits processor

来自 [`examples/llm-api/llm_logits_processor.py`](file:///workspace/examples/llm-api/llm_logits_processor.py#L35-60)。继承 [`LogitsProcessor`](file:///workspace/tensorrt_llm/sampling_params.py#L108-137) 实现"按生成长度调整 EOS 概率"：

```python
# llm_logits_processor.py:35-50（节选）
class GenLengthLogitsProcessor(LogitsProcessor):
    def __init__(self, tokenizer, boost_factor: float, p: int = 2, ...):
        self.eos_token = tokenizer.eos_token_id
        self.boost_factor = boost_factor
        self.token_count = 0
        ...
    def __call__(self, req_id, logits, token_ids, stream_ptr, client_id):
        # 原地修改 logits，提升/抑制 EOS
        ...
```

要点：
1. 自定义 processor 继承 `LogitsProcessor` 并实现 `__call__`，原地修改 `logits` 张量；
2. 通过 `SamplingParams(logits_processor=my_processor)` 注入，每个请求独立；
3. 框架还提供 `BatchedLogitsProcessor`（[sampling_params.py:140-168](file:///workspace/tensorrt_llm/sampling_params.py#L140-168)），在 `LLM` 构造期注入，跨请求批量处理——适合实现全局安全策略。

---

## 九、下一步

本文覆盖了 LLM API 层的"用户面"——`LLM` 类、配置体系、模型加载、采样参数、异步流式。`generate_async` 把请求交给 `self._executor.generate_async(...)` 后就离开本层了。下一篇将深入这个"执行器与调度层"：

- `GenerationExecutor` 如何在多 worker 间分发请求；
- `Scheduler` 与 `BatchManager` 如何做 in-flight batching；
- `KV Cache Manager` 如何分配/复用 KV 块；
- 投机解码、 disaggregated serving 在执行器层的协同。

➡️ 继续阅读：**04_执行器与调度层.md**

---

### 附录：关键文件索引

| 文件 | 作用 | 关键行 |
|------|------|--------|
| [`llmapi/__init__.py`](file:///workspace/tensorrt_llm/llmapi/__init__.py#L1-97) | 公共 API 导出 | 全文 |
| [`llmapi/llm.py`](file:///workspace/tensorrt_llm/llmapi/llm.py#L237-240) | `BaseLLM` 基类 | L237 |
| [`llmapi/llm.py`](file:///workspace/tensorrt_llm/llmapi/llm.py#L492-594) | `generate` 同步批处理 | L492 |
| [`llmapi/llm.py`](file:///workspace/tensorrt_llm/llmapi/llm.py#L597-712) | `generate_async` 异步入口 | L597 |
| [`llmapi/llm.py`](file:///workspace/tensorrt_llm/llmapi/llm.py#L1892-1918) | 对外 `LLM` 类 | L1892 |
| [`llmapi/llm_args.py`](file:///workspace/tensorrt_llm/llmapi/llm_args.py#L3721-3722) | `BaseLlmArgs` | L3721 |
| [`llmapi/llm_args.py`](file:///workspace/tensorrt_llm/llmapi/llm_args.py#L4236) | `TrtLlmArgs` | L4236 |
| [`llmapi/llm_args.py`](file:///workspace/tensorrt_llm/llmapi/llm_args.py#L4734) | `TorchLlmArgs` | L4734 |
| [`llmapi/llm_utils.py`](file:///workspace/tensorrt_llm/llmapi/llm_utils.py#L107-119) | `ModelLoader` | L107 |
| [`llmapi/llm_utils.py`](file:///workspace/tensorrt_llm/llmapi/llm_utils.py#L724-738) | `CachedModelLoader` | L724 |
| [`sampling_params.py`](file:///workspace/tensorrt_llm/sampling_params.py#L172-258) | `SamplingParams` | L172 |
| [`sampling_params.py`](file:///workspace/tensorrt_llm/sampling_params.py#L55-78) | `GuidedDecodingParams` | L55 |

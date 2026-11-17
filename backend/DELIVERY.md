# FusionPDF 后端到前端交付文档

## 1. 交付范围

后端只实现以下链路：

1. 上传 PDF，建立带过期时间的文档会话。
2. 按前端请求的页面执行 PaddleOCR 版面定位。
3. 识别正文、摘要和图注等可翻译区域，对外统一返回 `label=text`。
4. 对选中文本块调用 OpenAI 兼容的多模态大模型，返回逐块译文。

明确不实现：公式识别、表格识别、图表理解、图片/标题/页眉/页脚翻译、全文分析、插件账号、订阅、支付、数据库同步。

## 2. API 总表

| 方法 | 路径 | 用途 | 调用时机 |
| --- | --- | --- | --- |
| `GET` | `/api/v1/health` | 检查后端版本及服务端默认模型是否配置 | 启动设置页或诊断页 |
| `POST` | `/api/v1/documents` | 上传 PDF 并取得 `document_id` | 用户打开 PDF 后 |
| `POST` | `/api/v1/documents/{document_id}/text-blocks` | 对指定页定位正文段落，返回块坐标 | 页面进入可见区域或首次需要交互时 |
| `POST` | `/api/v1/documents/{document_id}/translations` | 翻译一个或多个文本块 | 鼠标悬停、点击或批量翻译时 |
| `POST` | `/api/v1/providers/test` | 测试前端填写的 URL、API Key、Model | 用户点击 Test 时 |

没有额外 API：PDF 页面渲染由前端 PDF.js 完成；裁图、块存储和过期清理全部是后端内部行为；不存在需要前端调用的删除会话接口。

## 3. 推荐前端调用顺序

```text
用户选择 PDF
  -> POST /api/v1/documents
  <- document_id, page_count

页面 1 进入可见区域
  -> POST /api/v1/documents/{document_id}/text-blocks {"pages":[1]}
  <- blocks[]，每块含 block_id、page、bbox、confidence

用户悬停或选择文本块
  -> POST /api/v1/documents/{document_id}/translations
     {"block_ids":["..."],"target_language":"Simplified Chinese","provider":{...}}
  <- translations[]，前端按 block_id 对应显示
```

同一页可重复请求定位；后端会用本次结果替换该页旧块。不同页面互不影响。

## 4. 关键约定

- 页码从 `1` 开始，不是 `0`。
- `bbox` 为 `[x0,y0,x1,y1]`，单位是 PDF point，原点是页面左上角，顺序按页内从上到下、从左到右。
- 前端用 PDF 页面显示宽高与页面 PDF point 尺寸的比例即可换算到 canvas 坐标。
- 后端内部会接收 `text`、`abstract`、`figure_caption`、`figure_title`；对外仍统一返回 `label="text"`。`paragraph_title`、`doc_title`、`header`、`footer`、`reference` 等继续过滤。
- 同页、同列、行距紧凑且带 bullet/number 标记的连续列表行会合并为一个翻译块；普通正文段落不会仅因距离接近而合并。
- 翻译是图像翻译：后端把裁出的文本块 PNG 以 data URL 传给多模态模型，因此配置的模型必须支持 `image_url` 输入。
- 翻译结果按 `document_id + block_id + source_language + target_language + Provider base_url + model` 缓存在内存中。API Key 不进入缓存键；相同请求不会重复调用上游模型。
- 缓存键同时包含 `reasoning_enabled` 和 `reasoning_effort`，reasoning 开关前后不会互相命中。
- 页面重新定位或文档会话过期时，对应缓存会失效。
- API Key 可以放在后端 `.env`，也可以由前端在每次请求的 `provider` 中临时传入；后端不持久化前端传入的 Key，也不会在响应里回显。
- 文档会话默认 30 分钟无访问后清理。块失效时接口返回 `document_expired`，前端应重新上传或重新定位。

## 5. 请求示例

上传：

```http
POST /api/v1/documents
Content-Type: multipart/form-data

file=<paper.pdf>
```

定位：

```json
{
  "pages": [1, 2]
}
```

翻译：

```json
{
  "block_ids": ["e2f5a774-84ad-4f4d-bdc5-15f62cb95aac"],
  "target_language": "Simplified Chinese",
  "source_language": "auto",
  "provider": {
    "base_url": "https://api.openai.com/v1",
    "api_key": "sk-...",
    "model": "gpt-4o-mini"
  }
}
```

服务端模型测试：

```json
{
  "provider": {
    "base_url": "https://api.openai.com/v1",
    "api_key": "sk-...",
    "model": "gpt-4o-mini"
  }
}
```

## 6. 响应与错误

成功响应模型以 `contracts/openapi.yaml` 为准。所有业务错误统一为：

```json
{
  "error": {
    "code": "invalid_page",
    "message": "One or more page numbers are outside the PDF.",
    "details": {
      "pages": [3],
      "page_count": 2
    }
  }
}
```

前端需要显式处理的错误码：

| code | HTTP | 前端动作 |
| --- | --- | --- |
| `unsupported_file` | 415 | 提示重新选择 PDF |
| `file_too_large` | 413 | 提示文件超过后端限制 |
| `document_not_found` | 404 | 清除本地文档状态，要求重新上传 |
| `document_expired` | 410 | 重新上传 PDF |
| `invalid_page` | 422 | 修正请求的页码 |
| `block_not_found` | 404 | 重新请求该页定位 |
| `layout_model_unavailable` | 503 | 提示本地 Paddle 模型未就绪 |
| `layout_failed` | 502 | 提示该页定位失败，可重试 |
| `provider_not_configured` | 400 | 展开设置面板，要求补全 URL/API/Model |
| `provider_timeout` | 504 | 提示模型超时，可重试 |
| `provider_request_failed` | 502 | 提示模型配置或上游服务异常 |
| `provider_output_truncated` | 502 | Provider 输出被 max_tokens 截断；提高 LLM_MAX_TOKENS 或缩短段落 |
| `provider_empty_content` | 502 | Provider 没有返回最终文本；检查模型和响应格式 |
| `provider_invalid_response` | 502 | Provider 响应结构无法解析；检查兼容接口 |

## 7. 运行配置

复制 `backend/.env.example` 为 `backend/.env`。必须按部署机器调整：

- `LAYOUT_DEVICE`：通常为 `cpu` 或 `gpu`。
- `LAYOUT_MODEL_NAME`：默认 `PP-DocLayout_plus-L`。PicoDet 仅作为实验配置，因两段 PDF 正文漏检，不建议作为默认模型。
- `LAYOUT_CONFIDENCE_THRESHOLD`：默认 `0.6`。PicoDet 实验配置可使用 `0.4`，但不能解决完整段落召回问题。
- `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`：服务端默认模型；如前端每次传 `provider`，可留空。
- `LLM_MAX_TOKENS`：首次 Provider 请求上限；`LLM_RETRY_MAX_TOKENS`：检测到 `finish_reason=length` 后一次性重试的上限。
- Provider 的 `reasoning_enabled` 默认 `false`，`reasoning_effort` 默认 `low`。DeepSeek 官方 `deepseek-flash` 支持 `low/high/max`；其他 Provider 不发送 reasoning 字段。
- 开启 reasoning 时，本次首次 token 预算为 `LLM_MAX_TOKENS × 4`，重试预算为 `LLM_RETRY_MAX_TOKENS × 4`。
- Provider 日志只记录 `finish_reason`、usage、content 类型、是否存在 reasoning_content 和响应耗时，不记录 Key、Authorization、全文或 reasoning 内容。
- `/api/v1/providers/test` 返回 `supports_reasoning`、`supports_reasoning_effort` 和 `reasoning_effort_values`；未知 Provider 返回 false，不做能力猜测。
- `CORS_ALLOW_ORIGIN_REGEX`：默认接受标准 32 位 Chrome 扩展 ID。
- `MAX_UPLOAD_MB`、`SESSION_TTL_SECONDS`：上传限制和会话有效期。

## 8. 后续开发原则

新增能力前先验证能否由现有接口完成。若只是展示或坐标换算，不得增加后端 API；若确需新能力，应先更新 `contracts/openapi.yaml`，再分别实现后端和前端，避免为同一语义增加重复端点。

## 9. 隐私与 Chrome Web Store

- OCR 文本、翻译上下文和文档摘要仍属于用户文档数据；发送给外部 Provider 时必须在隐私政策中披露。
- Benchmark 的 Provider Key 只能通过 `FUSIONPDF_PROVIDER_API_KEY` 环境变量或受保护 secret 注入，禁止作为命令行参数。
- 不得使用远程代码、`eval` 或 CDN 动态加载；OCR 模型若进入扩展包，必须是本地 MV3 打包资源。
- `/api/v2/documents/{document_id}/translations/stream` 已作为实验路径实现，但隐藏于稳定 OpenAPI；其契约隔离在 `contracts/experimental/streaming-openapi.yaml`，稳定 `contracts/openapi.yaml` 仍只描述 `/api/v1` 路径。
- SSE 使用现有后端 fetch 路径，不新增 Chrome 权限。

# SpectrumAgent

SpectrumAgent 是一个面向时频图（频谱图）的智能分析项目，提供：

- 频谱占用分析（`SpecOcc`）
- 混叠信号识别（`SpecCla`）
- 基于工具编排的 Agent 推理
- Web 端对话交互（SpecChat）


## 1. 主要功能

- 上传 PNG 时频图并在会话中保留附件上下文
- 按问题自动选择工具（占用分析 / 混叠识别）
- 流式输出“深度思考 + 正式回答”
- 会话管理：新建、历史列表、删除会话（含附件清理）

## 2. 项目结构

```text
SpectrumAgent/
├─ config/
│  └─ agent.yaml                  # 运行配置（内存文件、上传目录等）
├─ specchat_app/
│  ├─ __init__.py
│  └─ server.py                   # 根级兼容导入入口（转发到 src/specchat_app/server.py）
├─ src/
│  ├─ agent/
│  │  ├─ app.py                   # Agent 组装入口（工具注册、规划、执行）
│  │  ├─ core/                    # Planner / Workflow
│  │  ├─ interfaces/              # 聊天流、附件管理
│  │  ├─ memory/                  # 会话与附件索引持久化
│  │  ├─ mcp/                     # 工具注册与调用网关
│  │  ├─ skills/                  # 技能文档与规则
│  │  ├─ tools/                   # SpecOcc / SpecCla 推理工具
│  │  └─ assets/
│  │     ├─ models/               # 模型权重（specocc/speccla）
│  │     ├─ uploads/              # 上传附件缓存
│  │     ├─ outputs/              # 推理结果图输出
│  │     └─ memory/               # conversations.json
│  └─ specchat_app/
│     ├─ server.py                # FastAPI 服务
│     └─ web/                     # 前端页面（index/styles/app）
├─ start_specchat.bat             # Windows 启动脚本（默认 CALF 环境）
├─ start_specchat.ps1             # PowerShell 启动脚本
└─ README.md
```

## 3. 环境要求

- Python 3.9（建议与当前项目一致）


## 4. 安装依赖

在项目根目录执行：

```powershell
pip install -r requirements.txt
```

如果你使用 Conda（推荐）：

```powershell
conda create -n CALF python=3.9 -y
conda activate CALF
pip install -r requirements.txt
```

## 5. 配置

### 5.1 API Key

项目通过 DashScope 的 OpenAI 兼容接口调用 Qwen，需要在根目录 `.env` 配置：

```env
DASHSCOPE_API_KEY=your_api_key_here
```

### 5.2 运行配置

`config/agent.yaml`：

- `agent.memory.store_path`：会话存储 JSON
- `agent.attachments.upload_root`：上传附件目录

> 注意：YAML 必须使用空格缩进，不要使用 Tab。

## 6. 启动方式

### 方式 A：脚本启动（推荐）

```powershell
.\start_specchat.bat
```

或

```powershell
.\start_specchat.ps1
```

### 方式 B：手动启动

```powershell
set PYTHONPATH=src
python -m uvicorn specchat_app.server:app --host 127.0.0.1 --port 8080 --reload
```

启动后访问：

- http://127.0.0.1:8080

## 7. 模型文件要求

请确保以下权重存在：

- `src/agent/assets/models/specocc/specocc_best.pt`
- `src/agent/assets/models/speccla/speccla_best.pt`

否则工具调用会失败。

## 8. HTTP 接口（核心）

- `POST /api/sessions/new`：新建会话
- `GET /api/sessions`：会话列表
- `GET /api/sessions/{session_id}`：会话详情
- `DELETE /api/sessions/{session_id}`：删除会话
- `POST /api/attachments/upload`：上传 PNG 附件
- `POST /api/chat/stream`：SSE 流式对话

静态资源：

- `/static/*`：前端页面资源
- `/files/*`：`src/agent/assets` 下文件（上传图、结果图）

## 9. Agent 工作流

1. 前端提交 query + 当前附件引用
2. `chatbot.stream_chat` 解析会话上下文，选择分析对象
3. Planner 基于 skill docs/规则规划工具调用
4. Workflow 执行工具并聚合 `tool_result`
5. LLM 根据工具结果生成最终回答
6. 会话 turn（query、tool_result、final_answer）持久化


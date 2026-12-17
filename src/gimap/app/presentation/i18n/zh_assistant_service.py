"""Disclosure before an assistant request, and where its API keys are saved."""

ASSISTANT_SERVICE_ZH = {
    "AI service approval": "AI 服务授权",
    "Could not save your approval. It applies only to this request.": "授权未能保存，仅对本次请求有效。",
    "Approvals cleared in this window only. Settings could not be saved. "
    "Old approvals may return after restart. Stop active runs separately.":
        "仅当前窗口的授权已清除。设置未能保存，重启后旧授权可能恢复。正在进行的分析需要另行停止。",
    "Allow requests": "允许发送请求",
    "Share data with the AI service?": "允许向 AI 服务发送数据吗？",
    "AI analysis shares notes and standing instructions, file names and full paths, frame headers, "
    "geometry, settings and tool results such as curves and fits. The detector file stays local. "
    "A small q-map image requires separate approval.":
        "AI 分析会向所选服务发送笔记和常驻说明、文件名和完整路径、帧头、几何、设置，以及曲线、拟合等工具结果。"
        "探测器原文件留在本机。发送小幅 q 图需另行授权。",
    "Allow model listing and connection checks for {service}? This does not authorize analysis of your data.":
        "允许向 {service} 请求模型列表和测试连接吗？此授权不包括发送实验数据做分析。",
    "Allow analysis with {service}?": "允许将数据发送给 {service} 做分析吗？",
    "Allow analysis including small q-map images with {service}?": "允许将数据和小幅 q 图发送给 {service} 做分析吗？",
    "GIMaP remembers this choice for this service. You can clear approvals in AI settings.":
        "GIMaP 会记住对该服务的授权。可在 AI 助手设置里清除。",
    "Clear AI service approvals": "清除 AI 服务授权",
    "Approvals cleared. The next request will ask again. Stop active runs separately.":
        "授权已清除，下次请求时会重新询问。正在进行的分析需要另行停止。",
    "GIMaP saves keys in the operating system’s credential store when available. Otherwise it saves them in plain text in the user data folder.":
        "GIMaP 优先将密钥保存在操作系统的凭据存储中。如果没有可用的凭据存储，密钥将以明文保存在用户数据文件夹中。",
}

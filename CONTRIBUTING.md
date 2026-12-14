# Contributing · 贡献指南

A good report fits on one screen. Include a minimal original or redistributable task, model revision, backend, template, thinking mode, output limit, stop reason, expected answer and observed result. Say whether the failure is repeatable. Link a finding ID if relevant. Separate formatting, values, model behavior and runtime failures.

Prefer a new synthetic example over a private transcript. Do not attach credentials, host details, personal information, copyrighted prompts without permission, or private model outputs. Share the smallest safe reproducer. Keep all evaluation examples out of training.

Before a pull request run `python3 -m unittest discover -s tests -v`. If you change the explorer, also run `python3 tools/build_demo.py`. Keep both README files and the scoring definitions aligned. Preserve the released test set. Submit new cases separately.

请提供可公开的最小复现、模型版本、推理后端、模板、思考开关、输出预算、结束原因、期望结果与实际结果。优先提交原创合成样例，区分格式、内容、部署和评分问题。不要上传密钥、私人会话、服务器标识或没有授权的原题。修改代码后运行上述测试，更新界面时重建演示。请同步维护中英文说明，并将新增题目与已发布的评测集分开。

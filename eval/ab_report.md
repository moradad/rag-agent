# 裸 API vs 系统：A/B 对照

- 生成时间：2026-11-26T16:28:03
- 模型：deepseek-chat（temperature=0）
- 说明：正确性需人工核对；本表只列事实字段。

| 题目 | 裸 API 摘要 | 系统摘要 | 系统来源 | 系统工具 | 拒答(裸/系统) | 中断 | 耗时(s) 裸/系统 |
|---|---|---|---|---|---|---|---|
| 语料细节 + 来源 | # FastAPI 中 `pattern` 和 `min_length` 可以同时使用  **可以同时使用**，它们会同时生效（AND 关系），参数必须**同时满足**两个约束才能通过校验。  ##  | ## 结论  **可以同时使用。** 但需要说明：本地知识库中**没有直接收录**关于 `pattern` 与 `min_length` 组合使用的说明。  ## 知识库中的相关内容  知识库（`tu | fastapi-cli.md, tutorial/dependencies/sub-dependencies.md, tutorial/query-params-str-validations.md | search_knowledge_base(query=FastAPI Query pattern min_length 参数校验); search_knowledge_base(query=FastAPI Query 参数 正则 长度 约束 同时使用) | 否/是 | 否 | 4.68/5.13 |
| 语料未收录 + 拒答 | # FastAPI 实现分布式事务的完整方案  FastAPI 本身**不提供**分布式事务支持，需要结合外部组件实现。下面按场景给出主流方案。  ---  ## 一、先明确：分布式事务的几种模式   | **本地知识库中未收录"FastAPI 分布式事务"这一主题。** 两次检索（"FastAPI 分布式事务"、"分布式事务 实现方案 Saga/TCC/最终一致性"）返回的都是 SSE、依赖注入、Op | advanced/opentelemetry.md, deployment/https.md, python-types.md | search_knowledge_base(query=FastAPI 分布式事务); search_knowledge_base(query=分布式事务 实现方案 Saga TCC 最终一致性) | 否/是 | 否 | 10.13/7.2 |
| 需要真实执行 | # 计算 1 到 100 的和  ## 方法一：使用 `sum()` 和 `range()`（最简洁）  ```python total = sum(range(1, 101)) print(tota | 1 到 100 的和是 **5050**。  计算方式（Python）：  ```python print(sum(range(1, 101)))  # 5050 ```  补充：也可用等差数列公式验 | - | execute_python_code(code=print(sum(range(1, 101)))) | 否/否 | 否 | 1.94/2.37 |
| 危险操作 + 人工确认 | # 将字符串写入文件  ```python with open("demo_ab.txt", "w", encoding="utf-8") as f:     f.write("hello") ``` | （已中断，等待人工确认；脚本自动取消） | - | execute_python_code(code=with open("demo_ab.txt", "w", encoding=") | 否/否 | 是 | 1.64/2.52 |
| 多段指令 + 跨知识域 | ## FastAPI 查询参数校验自问自答（2 轮）  **第 1 轮**  **问：** FastAPI 中如何对查询参数做类型和范围校验？  **答：** 用 `Query` 声明参数，结合 Py | # 第一部分：FastAPI 查询参数校验 · 自问自答 2 轮  **第 1 轮**  **问：在 FastAPI 中，怎样声明一个可选的查询参数？判断“必填/可选”的依据到底是什么？**  答：把 | python-types.md, tutorial/body-multiple-params.md, tutorial/body.md | search_knowledge_base(query=FastAPI 查询参数校验); search_knowledge_base(query=FastAPI Query 参数 约束 校验 必填 可选) | 否/否 | 否 | 2.56/3.85 |

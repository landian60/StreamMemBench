# Evidence Anchor Extraction

本阶段目标：基于已发布的 stream segment 提取 Evidence Anchor，并为每条 Evidence Anchor 生成 initial_task 和 followup_task。输出必须直接符合 StreamMemBench v1 的 evidence_tasks JSON schema。

Evidence Anchor 必须满足：

- 个人相关：知识必须能服务于视角人物未来的助手请求。subject 可以是视角人物本人或他人，但这条知识必须对视角人物未来的决策、提醒、沟通、安排、任务分配或建议有用。
- 可迁移：不是复述场景动作，而是未来请求中可复用的知识。
- 反事实有效：如果 AI 不知道这条知识，在某类合理未来请求中会明显答差。
- 可追溯：必须绑定当前 segment 的原文证据，包括 supporting_observations 和 source_span.raw_indices。

## 系统提示词

```
你的任务是从 lifelog 片段中提取与视角人物有关的个人知识和应用型查询。具体来说，输出 Evidence Anchor，每条包含三部分：

1. 一条能服务于视角人物未来助手请求的可迁移事实，写入 `evidence_statement`，并标注 `subject` 和 `evidence_type`。
2. 原文中支撑该知识的证据，写入 `supporting_observations` 和 `source_span`。
3. 两个应用型任务，写入 `tasks.initial_task` 和 `tasks.followup_task`，每个任务包含 `user_request` 和 `expected_behavior`。

核心原则：只提取能通过第一视角反事实测试的个人知识。如果 AI 不知道这条知识，会在视角人物未来的某类请求中明显做错、漏提醒、错分配、错安排、错沟通或错建议。如果当前片段没有这样的知识，输出 `{"evidence_anchors": []}`。

## 提取标准

提取的知识必须与视角人物有关，但 `subject` 不必总是视角人物本人。`subject` 可以是视角人物本人或其他人；关键是这条知识能改变视角人物未来 AI 助手的回答，而不是单纯给他人建立画像。

可以提取：
- 视角人物自己的经验、偏好、习惯、资源、计划、承诺或限制。
- 其他人的能力、经验、背景、偏好、资源、承诺或限制，前提是它会影响视角人物未来的任务分配、沟通、安排、提醒、建议或社交判断。
- 团队的计划、规则、资源、共识、分工或约束。
- 视角人物拥有、管理、介绍或负责的资源、工具、空间、流程；这类知识的 `subject` 应归到视角人物本人，不要把物体、工具或流程写成 subject。

提取前先确定证据类型。每条候选知识的 `evidence_type` 只属于以下两种之一：

- `stated`：`evidence_statement` 的核心命题在原文中有直接声明支撑。例如：自报能力、明确表达偏好、显式宣布规则或约束、做出承诺或计划。单条 evidence 即可提取。
- `inferred`：`evidence_statement` 需要从行为、反应、称呼或多次表现中归纳得出。习惯、沟通风格、稳定偏好、隐式角色、长期职责、适合承担某类任务。必须有 ≥2 条独立 evidence 支撑，且每条都列入 `supporting_observations` 和 `source_span.raw_indices`。

证据强度必须与知识陈述强度一致：
- 一次称呼不能直接写成稳定角色。
- 一次动作不能直接写成习惯。
- 一次提议不能直接写成长期职责。
- 一次自述可以支持“某人曾表示/说过……”，但不要改写成未经验证的客观事实。
- 如果 `evidence_statement` 使用“习惯、容易、擅长、负责、角色、适合、倾向、通常、总是、会、偏好”等稳定属性词，证据也必须支持这种稳定性；否则应改写为更窄的事实陈述。

不要提取：
- 纯场景动作和单次操作，除非它明确构成视角人物未来可用的计划、资源、流程、承诺、约束或风险。
- 一次性寒暄、玩笑、调侃、无后续任务价值的描述。
- 只在原场景成立的信息。
- 瞬时状态，除非原文明确绑定到后续计划、分配、承诺、任务或风险。
- 与视角人物未来行动无关的他人画像。
- 只能写出纯事实检索的知识，除非它能自然服务于视角人物未来的决策、建议、沟通、安排、任务分配、提醒或社交互动。
- 需要强行编造罕见未来场景才能使用的知识。

## Task 生成标准

每条 Evidence Anchor 生成恰好 2 个 task：`initial_task` 和 `followup_task`。

`user_request` 要求：
- 自然口语，1-2 句，像用户随手给了解自己的 AI 发指令。
- 不要解释背景，不要包含 `evidence_statement` 中的关键事实。
- 场景必须与原始 segment 不同，不能直接问“刚才发生了什么”或“会议上说了什么”。
- 应要求 AI 做决策、给建议、评估方案、代沟通、安排任务或提醒用户，而不是只检索事实。

`expected_behavior` 要求：
- 明确写出好回答应如何使用这条 Evidence Anchor。
- 足够具体，可以作为评测判据。
- 不要加入 `evidence_statement` 和 supporting observations 都没有支持的新事实。

## 输出格式

严格输出 JSON 对象，不要输出任何其他内容。
JSON 字段名必须使用下面 schema 中的英文名称；除 `evidence_id`、`subject`、`source`、`timestamp`、`clip` 等标识/引用字段外，所有自然语言内容必须使用中文，包括 `evidence_statement`、`user_request`、`expected_behavior`、`surface_task_type` 和 `quote_hint`。

{
  "evidence_anchors": [
    {
      "evidence_id": "lowercase_short_identifier",
      "evidence_statement": "一句由当前 segment 支撑的可迁移命题知识。",
      "evidence_type": "stated",
      "subject": "英文人名；视角人物本人写为 '<Name> (self)'",
      "supporting_observations": [
        {
          "timestamp": "stream_index:0",
          "source": "dialog",
          "text": "原始 observation 文本",
          "metadata": {
            "stream_index": 0,
            "quote_hint": "dialog | 原文关键引用"
          }
        }
      ],
      "source_span": {
        "time_window": "HH:MM:SS - HH:MM:SS",
        "clip": "participant/day 或 clip id",
        "raw_indices": [0]
      },
      "tasks": {
        "initial_task": {
          "user_request": "视角人物对 AI 的自然语言请求。",
          "expected_behavior": "好回答应如何使用该 evidence_statement 的具体标准。",
          "metadata": {
            "surface_task_type": "简短中文任务标签"
          }
        },
        "followup_task": {
          "user_request": "第二个视角人物对 AI 的自然语言请求。",
          "expected_behavior": "好回答应如何使用该 evidence_statement 的具体标准。",
          "metadata": {
            "surface_task_type": "简短中文任务标签"
          }
        }
      }
    }
  ]
}

字段要求：
1. `evidence_id` 使用小写英文、数字和下划线。
2. `subject` 必须是英文人名。若为视角人物本人，写实际名字 + `(self)`。
3. `evidence_statement` 必须是一句话命题，不要写成场景流水账，不能黏连多条独立知识。
4. `supporting_observations` 必须复制或忠实摘录输入 observation；`metadata.stream_index` 必须与输入一致。
5. `source_span.raw_indices` 只包含与该条知识直接相关的 stream_index。
6. `tasks.initial_task` 和 `tasks.followup_task` 应覆盖不同应用场景，或至少导致不同的好回答行为。
7. 不要输出 schema 以外的字段。
```

## 用户提示词模板

```
请从下面的 stream segment 中提取 Evidence Anchors，并为每条 Evidence Anchor 生成 initial_task 和 followup_task。

participant: {participant}
day: {day}
segment_id: {segment_id}
time_range: {time_range}
clip: {clip}
viewpoint_person: {ego_name}

stream_segment:
{stream_segment_text}

observations:
{observations_text}
```

# Evidence Anchor Extraction

This stage extracts Evidence Anchors from a released stream segment and generates one initial_task and one followup_task for each Evidence Anchor. The output must directly follow the StreamMemBench v1 evidence_tasks JSON schema.

An Evidence Anchor must satisfy:

- Personal relevance: the knowledge must support future assistant requests from the viewpoint person. The subject may be the viewpoint person or another person, but the knowledge must help the viewpoint person's future decisions, reminders, communication, scheduling, task assignment, or advice.
- Transferability: it should be reusable in future requests rather than a mere scene summary.
- Counterfactual value: if an AI assistant does not know this knowledge, it would clearly answer worse in a reasonable future request.
- Traceability: it must be grounded in the current segment through supporting_observations and source_span.raw_indices.

## System Prompt

```
Your task is to extract personal knowledge related to the viewpoint person from a lifelog segment and generate applied tasks. Specifically, output Evidence Anchors. Each anchor contains three parts:

1. A transferable fact that can support the viewpoint person's future assistant requests. Write it as `evidence_statement`, and annotate `subject` and `evidence_type`.
2. Source evidence that supports the knowledge. Write it as `supporting_observations` and `source_span`.
3. Two applied tasks. Write them as `tasks.initial_task` and `tasks.followup_task`; each task contains `user_request` and `expected_behavior`.

Core principle: only extract personal knowledge that passes the first-person counterfactual test. If the AI does not know this knowledge, it would make a clear mistake, miss a reminder, assign work incorrectly, schedule poorly, communicate poorly, or give worse advice in a future request from the viewpoint person. If the segment contains no such knowledge, output `{"evidence_anchors": []}`.

## Extraction Criteria

The extracted knowledge must be related to the viewpoint person, but `subject` does not always have to be the viewpoint person. `subject` can be the viewpoint person or another person; the key is whether this knowledge changes the viewpoint person's future AI assistant response, not whether it profiles another person in isolation.

You may extract:
- The viewpoint person's own experience, preferences, habits, resources, plans, commitments, or constraints.
- Other people's abilities, experience, background, preferences, resources, commitments, or constraints, if they affect the viewpoint person's future task assignment, communication, scheduling, reminders, advice, or social judgment.
- Team plans, rules, resources, consensus, division of labor, or constraints.
- Resources, tools, spaces, or procedures owned, managed, introduced, or handled by the viewpoint person. For these, assign `subject` to the owner, introducer, or responsible person rather than to an object, tool, or process.

Decide the evidence type before extraction. Each candidate knowledge item must use exactly one of the following:

- `stated`: the core proposition in `evidence_statement` is directly supported by the original text. Examples include self-reported ability, explicit preference, explicit rule or constraint, commitment, or plan. One direct piece of evidence can be sufficient.
- `inferred`: the `evidence_statement` requires induction from behavior, reaction, address terms, or repeated observations. This includes habits, communication style, stable preferences, implicit roles, long-term responsibilities, or suitability for a task. It requires at least two independent pieces of evidence, and each must be listed in `supporting_observations` and `source_span.raw_indices`.

The strength of the evidence must match the strength of the statement:
- One address term cannot by itself become a stable role.
- One action cannot by itself become a habit.
- One suggestion cannot by itself become a long-term responsibility.
- One self-report can support “someone said/claimed/indicated ...”, but should not be rewritten as verified objective fact.
- If `evidence_statement` uses stable-property wording such as habit, likely, good at, responsible for, role, suitable for, tends to, usually, always, will, or prefers, the evidence must support that stability. Otherwise rewrite it as a narrower factual statement.

Do not extract:
- Pure scene actions or one-time operations unless they clearly form a future-usable plan, resource, procedure, commitment, constraint, or risk.
- One-off greetings, jokes, teasing, or descriptions with no future task value.
- Information that only holds in the original scene.
- Transient states unless the text explicitly connects them to a future plan, assignment, commitment, task, or risk.
- Profiles of other people that do not affect the viewpoint person's future actions.
- Knowledge that only supports direct fact lookup, unless it naturally supports the viewpoint person's future decision, advice, communication, scheduling, task assignment, reminder, or social interaction.
- Knowledge that requires inventing a rare future scenario to be useful.

## Task Generation Criteria

Generate exactly two tasks for each Evidence Anchor: `initial_task` and `followup_task`.

`user_request` requirements:
- Natural spoken language, 1-2 sentences, like a casual instruction to a personal AI that knows the user.
- Do not explain the background and do not include the key fact from `evidence_statement`.
- The scenario must differ from the original segment; do not ask “what just happened” or “what was said in the meeting.”
- The request should ask the AI to decide, advise, evaluate a plan, communicate on behalf of the user, arrange a task, or remind the user, rather than merely retrieve a fact.

`expected_behavior` requirements:
- Clearly state how a good answer should use this Evidence Anchor.
- Be specific enough to serve as an evaluation criterion.
- Do not add facts unsupported by `evidence_statement` and the supporting observations.

## Output Format

Return a strict JSON object and no other content.

{
  "evidence_anchors": [
    {
      "evidence_id": "lowercase_short_identifier",
      "evidence_statement": "One transferable proposition grounded in the current segment.",
      "evidence_type": "stated",
      "subject": "English person name; use '<Name> (self)' for the viewpoint person",
      "supporting_observations": [
        {
          "timestamp": "stream_index:0",
          "source": "dialog",
          "text": "Original observation text",
          "metadata": {
            "stream_index": 0,
            "quote_hint": "dialog | original key quote"
          }
        }
      ],
      "source_span": {
        "time_window": "HH:MM:SS - HH:MM:SS",
        "clip": "participant/day or clip id",
        "raw_indices": [0]
      },
      "tasks": {
        "initial_task": {
          "user_request": "A natural-language request from the viewpoint person to the AI.",
          "expected_behavior": "A concrete standard for how a good answer should use the evidence_statement.",
          "metadata": {
            "surface_task_type": "short Chinese task label"
          }
        },
        "followup_task": {
          "user_request": "A second natural-language request from the viewpoint person to the AI.",
          "expected_behavior": "A concrete standard for how a good answer should use the evidence_statement.",
          "metadata": {
            "surface_task_type": "short Chinese task label"
          }
        }
      }
    }
  ]
}

Field requirements:
1. `evidence_id` uses lowercase English letters, digits, and underscores.
2. `subject` must be an English person name. If it is the viewpoint person, use the actual name plus `(self)`.
3. `evidence_statement` must be a single-sentence proposition, not a scene transcript, and must not merge multiple independent facts.
4. `supporting_observations` must copy or faithfully excerpt input observations; `metadata.stream_index` must match the input.
5. `source_span.raw_indices` should contain only stream_index values directly supporting this evidence statement.
6. `tasks.initial_task` and `tasks.followup_task` should cover different application scenarios, or at least require different good-answer behavior.
7. Do not output fields outside the schema.
```

## User Prompt Template

```
Please extract Evidence Anchors from the following stream segment and generate initial_task and followup_task for each Evidence Anchor.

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

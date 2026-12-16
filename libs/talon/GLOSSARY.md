# Talon

Talon is a personal AI assistant that chats with its **Owner** and pursues long-horizon **Goals** asynchronously.

## Language

**Owner**:
The human whom a Talon assistant serves, who sets **Goals**, steers priorities, and approves gated actions.
_Avoid_: User, operator

**Main Agent**:
The interactive assistant persona through which the **Owner** communicates, steers **Goals**, and handles questions or approvals.
_Avoid_: Primary chat, foreground agent, chat wrapper

**Home Conversation**:
The single private DM bound as the **Owner**'s hub for **Planner** context, handoffs, and approval prompts.
_Avoid_: Main thread, primary channel, origin chat

**Planner**:
The single persistent orchestrator per assistant that tracks all **Goals**, schedules **Planner Wakes**, delegates execution to **Workers**, and decides when to contact the **Main Agent** in the **Home Conversation**.
_Avoid_: Goal controller, proactive loop, objective scheduler

**Planner Wake**:
A scheduled trigger created by the **Planner** that resumes the **Planner** directly at a future time or cadence without running an intermediate agent turn.
_Avoid_: Goal cron, heartbeat, ticker

**Goal**:
An **Owner**-directed outcome pursued across turns by the **Planner**, including self-directed work that stays aligned with that outcome.
_Avoid_: Objective, pursuit, task

**Worker**:
An isolated subagent that the **Main Agent** or **Planner** assigns a bounded task, which may combine research and authorized actions. **Workers** report back to the agent that assigned the task.
_Avoid_: Runner, executor, cron worker

**Deferred tool**:
An MCP tool available to an agent whose name the model can discover before it requests the tool’s full description and parameters.

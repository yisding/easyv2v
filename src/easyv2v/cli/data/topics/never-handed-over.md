The voice never handed the request to my agent.

1. Does the voice know what the agent does? easyv2v explain prompt app:app prints the prompt it gets. With an agent whose tools
   cannot be listed, add agent_can=["look up and change bookings"] and delegate_when=["the caller asks about an appointment"].
2. The voice can promise and not hand over. Rules find such turns and start the task: "recovered" in report.handoffs.
   recover_handoffs=False turns that off.
3. Requests that the rules miss: triage= takes your own classifier, called for each unclear turn.
4. Tools on GPT-Live need an agent: the voice model cannot call a function (E106).
5. A steering note close to the end of the caller's speech seems to suppress hand-offs. Leave when="soon" as it is.
6. Your code can start a task itself: session.tasks.ask("Look up the booking of the caller.").

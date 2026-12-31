# Playbook

A wave is a round of about four tasks. This page says how one ends in something the owner can
use. If you were asked for one thing, do just that. Steps 4 to 6 still apply if it changes the
owner's copy. [AGENTS.md](../AGENTS.md) holds the rules. Nothing here overrides them or gives
permission.

## Work counts when the owner has used it

A merged change has helped nobody until it runs in the copy of the app the owner uses. Between
23 and 31 December 2026, 33 pull requests merged and none reached that copy. When an update was
[the first task](https://github.com/sushiHex/hermes-realtime/issues/594#issuecomment-7971442478),
it was [done the same day](https://github.com/sushiHex/hermes-realtime/issues/594#issuecomment-7979935171).
The log of [two minutes of use](https://github.com/sushiHex/hermes-realtime/issues/594#issuecomment-7980414894)
then showed [a broken archive](https://github.com/sushiHex/hermes-realtime/issues/706).

So plan each wave backwards from the moment the owner uses the result.

## A wave, in order

1. **Catch up.** Read the last closing note. If merged work is missing from the owner's copy,
   rehearse it and ask to deliver it first.
2. **Choose.** Recommend four tasks that move the milestone's acceptance lines towards a pass.
   For the desktop version they are in [#159](https://github.com/sushiHex/hermes-realtime/issues/159).
   In each task's own issue, write what done means, when to stop and what happens if it fails.
   Ask in one message for all that only the owner can give: their voice, a sign-in, a quiet PC,
   time without their copy and a yes to each named action.
3. **Build.** Make the smallest change that reaches "done" and merge it under the rules.
4. **Rehearse.** Do this the day a change to the app merges, not at the end. On a throwaway copy
   with the real speech, model and task services, update from the owner's build, use it, stop it
   and go back. Ask before using the owner's sign-in or graphics card. Fix what breaks. If the
   fault is in the build they already have, rehearse a way around it.
5. **Deliver.** The day the rehearsal works, ask to bring the build to the owner's copy, with two
   or three things to try in about two minutes. Nothing is graded. Afterwards read the log. Record
   what they tried, noticed and left out, without quoting the conversation. If a missed quality
   target holds a build back for two days, say what it misses and ask whether they want it anyway.
   Never deliver one with an open failure in privacy, authority, process ownership or cleanup.
6. **Score.** Only when a milestone needs a verdict. Before the first scored run, name one build,
   the pass rules and the few faults that would justify a new build. A new build starts from zero.
   From the first scored run to the last, rehearse nothing, and change neither that build nor the
   owner's copy unless a scored step needs it. A line you couldn't run reads "not run", with the reason.
7. **Close.** Post the closing note, also when the wave only pauses.

## The closing note

Post it on the milestone's tracking issue.

```text
Owner's build:        <full commit>, since <date>, last used <date>
Merged, not in it:    <count, and the changes the owner would notice>
Promised, delivered:  <task by task, with evidence>
Rating:               <n>/10 against what the owner was promised, and why
Waiting on the owner: <question, asked when, what the wait costs>
Next time:            <one thing to do differently>
```

## When you notice this, do that

| You notice | Do this | Learned from |
| --- | --- | --- |
| A second failure of the same kind | Stop fixing cases. List the siblings, provoke the cause on purpose and change the one thing they share. If that is a time limit or a guard, the owner decides. | From 1 to 17 December, 17 of 57 runs on `main` failed, many waiting on slow storage. The owner chose [one rule for these waits](https://github.com/sushiHex/hermes-realtime/issues/634#issuecomment-7821471295). None of the 50 runs after its fix merged failed. |
| A fix for one place | Search for every place that holds the same fact. Keep the fact in one place in the same wave, or name what stays and why. | One of seven port checks was fixed in November and [#515](https://github.com/sushiHex/hermes-realtime/issues/515) listed the rest. In December [another one](https://github.com/sushiHex/hermes-realtime/pull/756) could stop a preview from starting or ending. |
| A test you are about to trust | Give it one case that must pass and one that must fail. Check that the test really sees your change. | An experiment [compared two identical versions](https://github.com/sushiHex/hermes-realtime/issues/594#issuecomment-7966811103). |
| An instruction the model doesn't follow | Reword it once, with the pass rule written first. If that misses, change what the model is given or what the app does with its answer. A retest is the owner's call. | Three wording changes and two fields the model filled in itself all failed over [723 test turns](https://github.com/sushiHex/hermes-realtime/issues/594#issuecomment-7967380928). |
| A check that holds back an answer | Count the right answers it loses as well as the wrong ones it stops. If only the form is wrong, propose a rule to the owner that delivers what passed every other check. | [28 of 29](https://github.com/sushiHex/hermes-realtime/issues/594#issuecomment-7984224306) answers discarded for their format were right. The owner then approved [a looser format rule](https://github.com/sushiHex/hermes-realtime/pull/713). |
| "It's built", "it's fixed", "it's running" | Open the thing you name and say what you saw. Otherwise write "not checked". | A claim and its first correction [were both wrong](https://github.com/sushiHex/hermes-realtime/issues/67#issuecomment-6283961887), because both came from reading the wrong function. |
| A handoff that has gone quiet | A reply is not a start. Look for proof of a start within minutes. If there is none, ask again and tell the owner. Take the work back only once you know the other side isn't running it. | A practice run [waited 16 hours](https://github.com/sushiHex/hermes-realtime/issues/159#issuecomment-8265993890) behind a request that had been answered within a minute. |
| Work that waits for the owner | Put the question first in every update, with what the wait costs. Offer a smaller step that needs less from them, and do what doesn't depend on it. Silence is never a yes. | A quiet PC was [asked for on 23 December](https://github.com/sushiHex/hermes-realtime/issues/594#issuecomment-8018392551). A week later it was still being asked for. |

## Keep this page short

It holds no status. Change it only at the end of a wave, with evidence, by replacing or removing
a line.

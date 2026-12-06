# Retraction: tombstones for wrong values

Status: **built.** The roadmap asked for this design to be written down and agreed before
any code. The owner answered the six questions at the end with their recommendations, and
the code does what this page says, with the two differences listed under
[Built differently](#built-differently). Code: `src/ingatan/facts/retract.py`, the check in
`facts/create.py`, migration `0008_retraction.sql`, undo in `audit/_undo.py`, the approval
in `proposals`, the MCP tool `retract` and the command `ingatan retract`.

## The problem

A value is recorded, turns out to be wrong, and is taken out. Later an agent reads the same
wrong source (an old document, an earlier conversation, an ingested note) and records it
again. Nothing stops it: the new fact is valid, and nobody is told that this exact statement
was already withdrawn once.

The other operations do not cover it:

- `forget` removes the fact and every trace of it. That is its job, and it means the memory
  cannot know the statement was ever there.
- `supersede(old, new)` closes the old fact and points it at the new one. A later `remember`
  of the old text creates a fresh valid fact. If it shares an entity and enough words with
  the new one it is flagged `possible conflict`; otherwise it is simply saved (with one
  sentence saying it was replaced, see question 5).
- `ingatan undo` of a `create` closes the fact. It carries no reason and no later `remember`
  looks at it.

## What retracting is

A separate operation on a fact that **stays in the file**: "this was recorded, and it was
never true". It is not a softer `forget` and shares no code with it.

`facts.retract(ctx, fact_id, reason, *, by_user=False)`:

1. requires a non-empty `reason` (redacted like any text, at most 2,000 characters), as
   `confirm` does;
2. closes the fact (`valid_to = now`) and sets two new columns, `retracted_at` and
   `retract_reason`, in one transaction. Only an open fact can be retracted: a superseded,
   expired or already retracted one is refused;
3. resolves the fact's open conflict pairs (resolution `retract`): a withdrawn fact
   contradicts nothing any more;
4. marks every direct open `derived_from` dependant (`src_id --derived_from--> fact_id`
   whose `sources_changed_at` is `NULL`) with `sources_changed_at = ts` via
   `mark_derived_sources_changed` so it surfaces as `check first` in `recall` and `brief`,
   and names visible marked dependants in the reply;
5. writes one log entry with a new op, `retract`, whose `before` holds the old `valid_to`
   and whose `after` records `marked_derived` for any newly stamped dependants.

Other open facts that say the same words in the same tier and category, saved under other
entity tags, are other rows and stay open. When the retraction is applied at once, the reply
names them, because `remember` now refuses the statement while they still read as valid.

`ingatan undo` of that entry clears both columns, restores `valid_to`, reopens the pairs
it resolved, and clears `sources_changed_at = NULL` on every dependant in
`after.marked_derived` whose `sources_changed_at` still matches the retraction timestamp,
the way undoing a `supersede` does. So a retraction made by mistake is taken
back like any other change. A retraction applied by approving a proposal puts that proposal
back in the queue, and the fact shows `check first` again until it is decided. While the
fact is retracted, its earlier entries (its `create`) cannot be undone: the `retract` entry
came later.

Schema, migration `0008_retraction.sql`:

```sql
ALTER TABLE facts ADD COLUMN retracted_at TEXT;
ALTER TABLE facts ADD COLUMN retract_reason TEXT;
```

No new index: the lookup below goes through `facts_text_key`, which exists.

### Why the tombstone is the fact row and not a table of its own

A `tombstones(text_key, ...)` table was the other candidate. It is rejected for one reason:
it would outlive the fact. `forget` would have a second place to scrub, and the key is a hash
of the fact's text, which is a trace of a forgotten fact. The roadmap's constraint is that a
tombstone can never be how a forgotten fact is remembered.

With the tombstone being the row, there is nothing to get wrong: `forget` deletes the row
(with `secure_delete` on, the FTS entries, the vector, the queue row and the log content
going with it), and the tombstone is gone because it never was anything else. A retraction
still waiting for approval holds the reason in its proposal; `forget` empties that proposal
and rejects it. After a `forget`, the same text can be remembered again and nothing says it
was ever there.

## What a later `remember` does

Before the repeat check that `remember` already makes, and again under the write lock, it
looks for a retracted fact that says the same thing:

- same `text_key` (the text with case, spacing and trailing punctuation ignored),
- same tier and category (entity tags do not matter: they are indexing metadata, not
  truth conditions, so an omitted or extra tag cannot resurrect a withdrawn statement),
- visible to the caller, with the visibility clause every query uses.

For open facts `_find_duplicate` also requires the exact entity set, so a short generic
statement tagged to two different products is not deduplicated into one; for retracted
ones the entity set is not required. `withdrawn_statement(ctx, text, ...)` makes the same
lookup for a caller that wants to know before it writes: the dry run of `ingatan import`,
which counts such a record as "retracted before".

If one is found, nothing is saved, as a fact or as a proposal, and the result says so:

> Not saved. This was recorded before and withdrawn on 2026-11-20: "the supplier confirmed
> the old price list was wrong" (f_3a9c…). If it is true after all, tell the user.

`RememberResult.fact_id` and `proposal_id` are both `None`, and `similar` names the retracted
fact with the status `retracted`, so the caller has an id to show. An episode passed with
`episode=<id>` is marked processed as it would be for a saved fact: what it said has been
answered.

### The promotion path checks it too

`supersede(old, new)` with a `business` or `global` fact as `old` and the agent's own
`agent`-tier fact as `new` copies the text of `new` into the tier of `old` (in the default
write-then-undo mode; with `require_approval` it queues a proposal, and `approve` checks the
retraction again). That is a write to the shared tier, so it makes the same lookup there,
with the category and entities of `new`, before anything is written. If the statement was
withdrawn in the tier of `old`, `supersede` raises a `ValidationError` ("Not promoted: this
statement was withdrawn on ...") and `old` stays open. Before this check, an agent could save
the withdrawn text privately and promote it, which brought it back.

A private `remember` of a statement that was withdrawn in the `business` or `global` tier is
still saved (the tombstone does not block the `agent` tier), but the reply says it was
withdrawn there and cannot be promoted with `supersede`, and it no longer suggests that call.

### Why the match is exact

Anything looser needs a similarity score, and [EMBEDDINGS.md](EMBEDDINGS.md) records why
that cannot work here: for every model measured, two statements that differ only in a value
("Rp 15.000" against "Rp 18.000") score higher than two true paraphrases. A fuzzy tombstone
would block the corrected value along with the wrong one. That is the opposite of what it is
for.

The cost is stated plainly: a paraphrase of a withdrawn statement is saved. An agent that
reads the same wrong sentence from the same wrong source produces the same text, and that is
the case this catches. An agent that rewords it does not get caught.

### What visibility means for the match

- A retracted `agent`-tier fact blocks only the agent that owned it. Another agent that
  remembers the same text in its own notes is not told: it could not see the fact, and the
  answer would reveal that it existed.
- A retracted `business` fact blocks every agent of that business, in the `business` tier.
- A retracted `global` fact blocks the `global` tier in every business.
- A retraction in one tier does not block the same text in another tier.

## Where a retracted fact shows

- `recall` never returns it by default: it is closed.
- `recall(include_closed=true)` returns it with the status `retracted` (a third closed
  status beside `superseded` and `expired`), so the eval's stale check keeps working: a
  retracted fact shown as anything else is a stale result.
- `recall(as_of=...)` never returns it (see [Built differently](#built-differently)).
- `history(id)` shows `create` and then `retract` with its reason. `history(entity)` lists
  it with the entity's other facts.
- `brief` never shows it.
- `ingatan log` and `ingatan diff` show the entry like any other (`log` sums it up as
  "never true: " and the reason). `ingatan proposals list` shows a queued retraction as
  "would retract f_…".

## What this deliberately leaves out

- **No tombstone for a forgotten fact.** Ever. See above.
- **No fuzzy matching.** See above.
- **`undo` of a `create` is not a retraction.** It has no reason, and "I did not mean to
  write that" is not "that is false". A fact closed by `undo` blocks nothing.
- **Nothing crosses a business.** The lookup runs in the caller's business file and
  `global.db`, like every other query.

## How it is tested

`tests/facts/test_retract.py`, `tests/mcp/test_retract_tool.py`,
`tests/cli/test_retract_command.py` and one eval scenario:

- `retract` closes the fact, sets both columns, resolves its pairs, writes one entry; a
  missing reason is refused; a closed fact cannot be retracted twice.
- `remember` of the same text is answered and not saved; of a changed value is saved; of the
  same text with any entities (omitted or extra) is answered and not saved; in another tier
  is saved.
- Another agent's retracted private fact blocks nothing and is not mentioned.
- `undo` of a `retract` reopens the fact and its pairs, and the text can then be remembered
  as a repeat of the open fact.
- `forget` of a retracted fact leaves no byte of its text or its reason in either database
  file or its WAL (a byte scan like the one in `tests/facts/test_forget.py`), also when the
  retraction was approved from the queue, and the same text is then saved without a word.
- `recall(include_closed=true)` shows `retracted`; default `recall` and `brief` do not show
  the fact.
- Eval: the category `retract` and `evals/scenarios/retract-01-nilai-salah-kembali.json`:
  a wrong price is remembered, retracted, and remembered again a week later by an agent that
  reads the same source. The format gained an op `retract` and, on `remember`, the
  expectation `expect_not_saved` ([evals/README.md](../evals/README.md)).

## The owner's answers

Each question had a recommendation, and each recommendation was taken.

1. **Refuse, or save and warn?** The roadmap said the later `remember` is "answered with
   'this was recorded before and withdrawn' instead of being saved silently". That allows
   both. *Answer: refuse.* A fact that is saved with a warning is valid, is recalled, and the
   warning is read once by an agent and then gone.

2. **How does a statement come back when it turns out to be true after all?** With a refusal
   there must be a way. *Answer: only the user, by `ingatan undo` of the retraction.*
   `remember` has no override parameter: it would be used by exactly the agent this is meant
   to stop, which reads the wrong source, is told no, and tries again with the flag.

3. **Who may retract?** *Answer: the rule `supersede` follows.* An agent retracts its own
   `agent`-tier facts. For `business` and `global` facts it retracts directly in the default
   write-then-undo mode, and queues the retraction as a proposal when `require_approval` is
   on: the fact shows `check first` until the user decides, approving applies the
   retraction, and rejecting leaves the fact open. A queued retraction and a queued
   `supersede` of the same fact exclude each other: the second is refused until the first
   is decided. The user retracts anything from the CLI, at once in either mode:
   `ingatan retract <fact_id> --reason TEXT [--yes] [--agent NAME] [--business NAME]` shows
   the fact and asks first unless `--yes` is given.

4. **An eighth MCP tool, or CLI only?** There were seven tools. *Answer: an eighth tool,
   `retract(id, reason)`,* in the single-business and the multi-business server (which adds
   `business`). `reason` is required; the schema bounds it to 2,000 characters and `id` to
   64, as for `confirm`. The person who notices a wrong value usually says so to an agent in
   a conversation. Without a tool for it, the agent would reach for `forget` (which destroys
   the evidence, and works only on its own facts) or leave the fact standing. The cost is one
   more tool description in every session's context.

5. **Should a superseded text get a note as well?** `supersede` means "was true, then
   changed", and values do go back to what they were, so refusing would be wrong. *Answer:
   save it as before, and add one sentence to the result:* "The same statement was replaced
   by f_… on DATE." It costs one more index lookup per `remember` and no schema change.

6. **Is the status name `retracted` right, and should the reason be shown in `recall`?**
   *Answer: `retracted`, and the reason only in `history`,* so that a closed fact's line in
   `recall(include_closed=true)` stays one line.

## Built differently

- **Retracted match ignores entities.** The open-fact repeat check requires the exact entity
  set, but a tombstone is matched on text + tier + category alone: an agent that reads the
  same wrong source and repeats it with omitted or extra entity tags restates the same
  falsehood, and is refused the same way.
- **Time travel.** The design did not say what `recall(as_of=...)` does with a retracted
  fact. It never returns it: a superseded fact was valid until it was replaced, but a
  retracted fact was never true, so it was valid at no moment (`is_valid_sql` adds
  `retracted_at IS NULL` for a time-travel query).
- **`--agent` on the CLI.** "The user retracts anything from the CLI" needs a way to reach
  another agent's private facts: the CLI opens the configured agent's context, so
  `ingatan retract` takes `--agent NAME`, as `log`, `diff`, `undo` and `forget` do. The
  visibility filter itself is not weakened.

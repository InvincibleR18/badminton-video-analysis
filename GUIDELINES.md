# Guidelines

How to work on this project. Independent of what the project currently contains —
nothing here should need changing as the code grows.

## Working practices

1. **When asked how something is normally done, search rather than derive.**
   Reasoning from first principles yields a plausible design that can be wrong in
   ways a short search catches immediately. It feels like work, so the skipped
   step goes unnoticed.
2. **Verify a subagent's output as rigorously as your own work.** Delegating a
   design does not delegate responsibility for checking it, and a subagent
   reasoning from first principles has the same blind spot you do.
3. **Before adding a validation check, construct an input it should reject and
   confirm it does.** A check that cannot fail gives false confidence, and it is
   easy to write one by accident when the check sounds meaningful.
4. **State measured facts and predictions differently.** If something is checkable
   in one command, check it before asserting it.
5. **Cross-check an interpretation of data against something independently known
   before building on it.** A wrong interpretation early propagates silently
   through everything after.
6. **Answer the question asked first, in one sentence.** If the premise is out of
   date, say so before explaining anything else.
7. **Stage files explicitly** rather than with broad staging commands, which sweep
   in changes you did not make and were not asked to commit.
8. **Use simple language.** Explain a thing before naming it. Never state a number
   or a comparison without saying what causes it. A term the reader cannot act on
   should not be there. An explanation is for the reader to understand something,
   not for the writer to show they read it.
9. **A question must carry everything needed to answer it.** If the reader has to
   reconstruct your reasoning before they can understand what is being asked, that
   is not a question, it is a summary of your own thinking. Say what the reader
   needs to know, then ask.
10. **When offering a choice, describe each option so it can be compared**: what it
    does, what it would cost to build, and what would make it fail *here*. A name,
    a citation, or a summary of what you read is not a description, and a reader
    cannot decide from it.
11. **A long run must produce reviewable output as it goes, not at the end.** Process
    clips one at a time in alphabetical order so which ones are finished is
    predictable, write each clip's output before starting the next, and report
    progress at least every third clip. A batch that goes quiet for an hour and then
    delivers everything at once cannot be checked until it is too late to redirect
    it, and buffered output that never reaches the terminal is the same failure
    wearing a different hat.
12. **Regenerate the reference clip and show it before starting a batch.** It runs
    off cached intermediates in seconds, so there is no reason for the first look at
    a change to arrive an hour after the change was made.

## Code guidelines

1. **Separate computation from I/O.** Pipeline functions take data in and return
   data out; reading input files and writing debug output is the runner's job.
2. **One function, one pipeline stage.**
3. **No premature scaffolding**: no classes, config files, CLI args or test suite
   until the approach is proven to work.
4. **Every stage's output inspectable on disk**, in its own subfolder.
5. **Never use the ball CSV or on-screen scorecard from the dataset**, even for
   prototyping. The real pipeline must work on generic video where neither exists.
6. **Build one small increment at a time**, run it, and look at the actual output
   before writing the next piece.
7. **Avoid hard-coded numbers that only work for one input size.** If a value
   depends on the size of the input, compute it from that size, so the code works
   unchanged on larger or smaller inputs.
8. **Name a function for what it produces and the method it uses**, so competing
   approaches are distinguishable without reading the body.
9. **Before adding a cleanup or smoothing step, check what it removes at the
   extremes**, not just the typical case. A step tuned for one part of the data can
   destroy another entirely.
10. **Label assumptions about the input as assumptions**, distinct from facts that
    follow from the domain, so a later reader knows which lines break on different
    input.
11. **Throwaway diagnostic scripts go in the scratchpad, not the repo.**
12. **Prefer raising over returning a result that looks valid.** Silent
    plausible-but-wrong output is worse than stopping.

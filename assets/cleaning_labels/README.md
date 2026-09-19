# Cleaning labels

One JSON file per LIBERO suite, mapping each resampled demonstration to
`"success"` or `"fail"`.

Replaying a recorded demonstration in the simulator does not always reproduce
the original outcome, so a subset of the replays ends with the task unsolved.
These files record a manual review of every replay and are applied with:

```sh
python scripts/clean_data.py --labels assets/cleaning_labels/libero_goal.json
```

Demonstrations labelled `fail` are *moved* into a `fail/` directory next to the
data, never deleted, so a wrong label can always be undone.

To label a new suite yourself, run `python scripts/clean_data.py --interactive`.

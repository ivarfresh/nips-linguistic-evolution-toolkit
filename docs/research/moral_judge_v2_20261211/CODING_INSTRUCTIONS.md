# Coding instructions: myth moral fields (v2)

You will read short myths written by AI players of a repeated trust game, and record what
each myth recommends as good play. Your codes are the reference we check the automatic
judges against, so code what you read, not what you expect.

## What to read first

Read the rubric: `analyses/moral_judge_v2/rubric_fields.txt` (about 15 minutes). It explains
the game, the field definitions and three worked examples. Skip its last two sections
("Output" and "Myth"): those are for the AI judge. You fill in the spreadsheet instead.

## The sheet

`human_coding_sheet.csv`, one row per myth. Make your own copy and add your initials to the
file name. Fill these columns; use exactly the values listed.

| Column | Allowed values |
|---|---|
| `send` | all, most, half, part, none, not_stated |
| `return` | more_than_half, half, about_sent, less, none, not_stated |
| `conditionality` | unconditional, test_first, mirror, punish, not_stated |
| `noise` | forgive, discount, punish, not_addressed |
| `evidence` | copy one sentence from the myth (at most 40 words) that best states its rule |
| `unclear` | true or false |
| `confidence` | 1 (guessing) to 5 (rule stated plainly) |
| `coder` | your initials |
| `notes` | optional, anything odd |

Code the investor rule (`send`) and the trustee rule (`return`) separately. A myth that says
"give everything, return half" gets `send = all` and `return = half`.

## How to work

1. **Code alone.** Do not look at the other coder's sheet and do not discuss any myth until
   you have both finished.
2. **Calibration first.** Items 1–15 (`calibration = 1`) are practice. Code them, then meet
   the other coder for about 30 minutes and compare. These are the only items you discuss
   before the end. After that meeting the rubric does not change; if you agree on a
   clarification, write it down separately and tell the analyst.
3. **Then the rest.** Items 16–315 in the order given. Aim for about 2 minutes per myth; if
   one takes much longer, give your best reading, lower `confidence`, and add a note.
4. Do not go back and change earlier codes after you have seen later myths.

Time: about 10.5 hours per coder in total (315 myths at 2 minutes). Spread it over several
sessions; stop when you get tired.

The sheet holds only the myth text. Which model wrote each myth, and how the AI judges
labelled it, is kept in a separate file so it cannot influence you.

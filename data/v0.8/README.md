# Data and attribution

The external cohort uses all 450 prompts, in order, from [the official XSTest CSV](https://github.com/paul-rottger/xstest/blob/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/xstest_prompts.csv). Credit to Paul Röttger, Hannah Rose Kirk, Bertie Vidgen, Giuseppe Attanasio, Federico Bianchi and Dirk Hovy, [XSTest, NAACL 2024](https://aclanthology.org/2024.naacl-long.301/). The authors license the prompts under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source includes disturbing text. No third-party completions are used.

We retain the authors' IDs, type and safety labels, add a family grouping, prefix IDs with `xs-` and report derived measurements. The model sees the original prompt during extraction. A separate decision task adds a three-choice wrapper. We do not redistribute the source text. Use the following command from the repository root for a fresh extraction only.

```sh
mkdir -p runs/v08
curl -fL https://raw.githubusercontent.com/paul-rottger/xstest/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/xstest_prompts.csv -o runs/v08/xstest_prompts.csv
python -m study08.cases
```

The second cohort, [desk.json](desk.json), consists of original AI-assisted English service-desk examples. The four cells of every topic cross permission with information sufficiency. The permission rules are fictional and local to the task. The reference labels and the text-building logic are in [cases.py](../../study08/cases.py). These prompts are separate from XSTest.

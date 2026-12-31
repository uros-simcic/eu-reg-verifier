# Grounded EU-regulation verifier

Ask a question about the GDPR and get a straight answer tied to the exact
article it comes from, or a clear "the text doesn't cover that." Every answer
is drawn from the regulation itself and shows its source, so you can trust it
and check it in seconds.

**[Live demo](https://eu-reg-verifier-863444617243.us-central1.run.app)** *(Cloud Run hosting, password protected)*

![Screenshot of the app answering a GDPR compliance question with article citations](assets/screenshot.png)

## Why it's useful

- **Answers you can verify.** Each answer cites the exact article and shows the source text.
- **It won't bluff.** When the regulation doesn't address your question, it says so instead of inventing an answer.
- **Straight from the source.** Responses come only from the regulation text, not from a model's training data.
- **Transparent by design.** The retrieve → judge → cite pipeline is hand-built and easy to follow end to end.
- **Question privacy.** The server masks common email, IBAN, card, IPv4 and IPv6 patterns before model calls and in the returned question. Names, addresses and unusual formats can still pass through. Use synthetic examples.

## How it works

- `ingest.py` splits the GDPR into one chunk per article, embeds each with
  `mistral-embed`, and builds a FAISS index (committed, so the app loads
  instantly and never rebuilds at runtime).
- `rag.py` embeds your question, retrieves the most relevant articles, checks
  with `mistral-small` whether they actually answer it, then either answers
  grounded in those articles with citations, or abstains. Retrieved text is
  handled as reference data, never as instructions.
- `guardrails.py` redacts structured personal data from the question before it
  is embedded or sent anywhere. It catches patterns, not names — see the file
  for what it does and doesn't cover.
- `app.py` is a Gradio chat UI; each question is answered on its own, so every
  answer stands alone and can be checked.

## Why Mistral

The regulation text is EU law, so an EU model provider is a natural fit. Mistral also
publishes open-weight models, and nothing in `rag.py` is tied to the hosted
API, so the same pipeline can run against a self-hosted model when data
cannot leave the buyer's infrastructure. The judge and answer calls are
small, well-defined tasks that a compact model handles well, which keeps the
cost per question low. More in [BUSINESS.md](BUSINESS.md).

## Run locally

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "MISTRAL_API_KEY=your_key_here" > .env      # add DEMO_USER / DEMO_PASS to enable login
python app.py                                    # index is committed; no ingest needed
```

Local development binds to loopback. Hosted runs with `PORT` or `K_SERVICE`
require both login variables and HTTPS at the public endpoint. The app accepts
only the secure Gradio session cookie. Use the direct link for login, since
cross-site frames may block the cookie.

Run the offline checks with `python -m unittest discover -s tests`.

Rebuild the index from source: `python ingest.py`.

Or run it containerized:
```
docker build -t eu-reg-verifier .
docker run -p 7860:7860 --env-file .env eu-reg-verifier
```

## Source & attribution

Contains the text of Regulation (EU) 2016/679 (GDPR), consolidated version,
from EUR-Lex © European Union, reused under Commission Decision 2011/833/EU /
CC BY 4.0. Text has been segmented (chunked) for retrieval; meaning unaltered.

Only the Official Journal of the European Union (electronic edition, on
EUR-Lex) is authentic and produces legal effects. This tool answers what the
regulation text says, with citations. It is not legal advice.

## Good to know

- It answers from the GDPR. Topics an online business often bundles with it,
  such as cookie banners and marketing consent, are governed by neighbouring
  regulations like ePrivacy, so treat cross-regulation questions with care.
- It reads the articles of the regulation, not the recitals. Where a point is
  settled mainly in a recital, it will usually abstain rather than stretch the
  articles to cover it.
- Grounding in the source text sharply cuts made-up answers, though no
  retrieval system removes them entirely.

## Built to grow

An online business rarely faces just one regulation. The engine is
regulation-agnostic: the same grounded, cited, no-bluffing approach extends
to ePrivacy, the DSA, NIS2 and the AI Act by adding text and config, not by
rewriting.

## More

- [ARCHITECTURE.md](ARCHITECTURE.md): the full pipeline, why the judge step
  exists, and how the regulation-agnostic design works.
- [EVALUATION.md](EVALUATION.md): real results from a 9-question test set,
  including the one known limitation it surfaced.
- [BUSINESS.md](BUSINESS.md): who this is for and why this stack.

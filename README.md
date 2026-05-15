# Llama-3.2-1B-Instruct fine-tuned on Kölsch

LoRA fine-tuning of [`meta-llama/Llama-3.2-1B-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct)
on **Kölsch** — the Ripuarian dialect spoken in and around Cologne, Germany.
The corpus is scraped from two sources: the
[Kölsch Wikipedia](https://ksh.wikipedia.org) (~3,000 articles) and
the song archive of the
[Akademie för uns kölsche Sproch](https://www.koelsch-akademie.de/liedersammlung)
(~1,600 songs).

Training is continued-pretraining-style raw-text LoRA via
[PEFT](https://github.com/huggingface/peft) + [TRL](https://github.com/huggingface/trl)'s
`SFTTrainer`. Two adapters are produced:

| Adapter | Trained on |
|---|---|
| `llama-3.2-1b-instruct-finetuned`        | Kölsch Wikipedia |
| `llama-3.2-1b-instruct-finetuned-songs`  | Above adapter continued on the song corpus |

The "-songs" adapter is the same LoRA weights trained further on additional data, 
so loading just that one adapter on top of base Llama reproduces 
the cumulative effect of both training rounds.

---

## Repository layout

```
fine_tuning/
├── README.md
├── requirements.txt
│
├── scrape_ksh_wikipedia.py    # MediaWiki API scraper -> text_files/wiki/*.txt
├── scrape_ksh_songs.py        # koelsch-akademie.de scraper -> text_files/songs/*.txt
├── count_words.py             # corpus statistics (recursive, per-subfolder)
│
├── fine_tune.py               # LoRA SFT trainer (fresh or continued)
├── run_inference.py           # CLI for generating text with the adapter
│
├── text_files/
│   ├── wiki/                  # one .txt per Wikipedia article
│   └── songs/                 # one .txt per song
│
├── outputs/
│   ├── llama-3.2-1b-instruct-finetuned/
│   │   ├── adapter/                  # LoRA adapter (~44 MB)
│   └── llama-3.2-1b-instruct-finetuned-songs/
│       └── adapter/
│
└── training_log_568k    # captured training stdout
```

---

## Requirements

- Python 3.10+
- A CUDA-capable GPU is strongly recommended for training (a single
  24 GB card is more than enough for 1B params with LoRA + bf16). CPU /
  Apple Silicon work for inference.
- Access to `meta-llama/Llama-3.2-1B-Instruct` on Hugging Face
  (gated model — accept the licence on the model page and run
  `huggingface-cli login` once).

```bash
pip install -r requirements.txt
```

`requirements.txt` pins the main libraries:

```
torch>=2.2
transformers>=4.45
datasets>=2.20
peft>=0.13
trl>=0.11
accelerate>=0.34
bitsandbytes>=0.43 ; platform_system != "Darwin"
tiktoken>=0.7
sentencepiece>=0.2
protobuf>=4.25
requests>=2.31
beautifulsoup4>=4.12
```

---

## 1. Building the corpus

Both scrapers are idempotent — they skip any file already on disk, so
re-running resumes where the previous run left off.

### Kölsch Wikipedia

```bash
python scrape_ksh_wikipedia.py                       # default: 500 articles
python scrape_ksh_wikipedia.py --max-articles 5000
python scrape_ksh_wikipedia.py --start-from "Köln" --max-articles 100
```

Articles are written as `text_files/wiki/<sanitised_title>.txt`, plain-text
extracts (no infoboxes, no nav, no markup).

### Song lyrics

```bash
python scrape_ksh_songs.py                           # all categories
python scrape_ksh_songs.py --max-songs 50            # cap output (per run)
python scrape_ksh_songs.py --category Karneval       # one Kategorie only
```

Each output file contains the song title, the Quelltext (original source
text), and the Akademie spelling — the German translation is intentionally
excluded so the model only sees Kölsch.

### Corpus statistics

```bash
python count_words.py                  # default: ./text_files (recursive)
python count_words.py --top 20         # show top 20 largest files
python count_words.py --all            # per-file breakdown for every file
```

Reports total words, total characters, average words/file, the top-N
largest files, and a per-subfolder summary (so you can see wiki vs. songs
contribution at a glance).

#### Statistics for the committed adapters:
```
Per-file (top 10 by word count):
  file                                 words       chars
  ------------------------------  ----------  ----------
  wiki/Walk_of_Fame_zo_Filme.txt       5,667      37,586
  wiki/Christoph_Kolumbus.txt          4,881      30,157
  wiki/Zweide_Weltkresch.txt           4,394      25,449
  wiki/1._FC_Köln.txt                  3,571      20,951
  wiki/Wööterböcher_op_Platt.txt       2,642      21,734
  wiki/Mestreechs.txt                  2,331      13,726
  wiki/Langefääl.txt                   2,317      15,628
  wiki/Rhinglandahler.txt              1,989      17,367
  wiki/Olpe_(Kürten).txt               1,972      13,542
  wiki/Noodrhing-Wäßßfaale.txt         1,818      13,509

Per-subfolder:
  subfolder     files         words         chars
  ---------  --------  ------------  ------------
  wiki          3,076       568,642     3,487,366
  songs         1,660       548,840     2,892,997

Summary:
  folder       : /Users/aleksandrprokopev/Documents/llm_test_framework/fine_tuning/text_files (recursive)
  files        : 4,736
  total words  : 1,117,482
  total chars  : 6,380,363
  avg words/file: 236.0
```

Thus, the `llama-3.2-1b-instruct-finetuned/adapter` (wiki) is trained on 568642 words in 3076 files - average 184.86 words per file;
and the `llama-3.2-1b-instruct-finetuned-songs/adapter` is trained on top of the wiki, so additionally 548840 words in 1660 - average 330.62 words per file.
---

## 2. Fine-tuning

### Fresh run on the wiki corpus

```bash
python fine_tune.py
```

Defaults (see `FineTuneConfig` in `fine_tune.py` for the full list):

| Setting | Value |
|---|---|
| Base model         | `meta-llama/Llama-3.2-1B-Instruct` |
| Training data      | `text_files/wiki/` |
| Output dir         | `outputs/llama-3.2-1b-instruct-finetuned/` |
| Epochs             | 3 |
| Effective batch    | 16 (2 × 8 grad-accum) |
| LR / scheduler     | 2e-4 / cosine, 3 % warmup |
| LoRA rank / alpha  | 16 / 32, dropout 0.05 |
| LoRA targets       | `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj` |
| Precision          | bf16 (use `--use-4bit` style flags or edit `CFG` for QLoRA) |
| Max sequence len   | 2048 |

Each file in the training folder becomes one sample: the filename (with
underscores converted to spaces) is prepended as a title, separated from
the body by a blank line — e.g. `Köln_(Stadt).txt` → `"Köln (Stadt)\n\n<contents>"`.

### Continued training (wiki → wiki + songs)

The "-songs" adapter was produced by loading the wiki adapter as the
starting point and continuing to train *those same LoRA weights* on the
songs corpus:

```bash
python fine_tune.py \
    --train-data-dir text_files/songs \
    --resume-from-adapter outputs/llama-3.2-1b-instruct-finetuned/adapter \
    --output-dir outputs/llama-3.2-1b-instruct-finetuned-songs \
    --num-train-epochs 3
```

Internally, this loads the base model and then attaches the existing
adapter with `PeftModel.from_pretrained(model, adapter_path, is_trainable=True)`
so the LoRA weights keep training instead of starting from a fresh
zero-initialised adapter. The resulting `adapter_model.safetensors`
therefore contains the cumulative effect of both training rounds — you
do **not** need to ship the first adapter alongside it.

### Outputs

Each run produces, under its `output_dir`:

- `adapter/` — the LoRA adapter (~60 MB incl. tokenizer files); this is
  what you load on top of base Llama at inference time.
- `merged/` — the full base + LoRA model fused into a single bf16
  checkpoint (~2.4 GB); useful for handing the model to tooling that
  doesn't speak PEFT (Ollama, llama.cpp via GGUF conversion, vLLM, …).
  *(isn't committed)*
- `checkpoint-N/` — intermediate trainer states (model + optimizer);
  safe to delete after training completes. *(isn't committed)*

---

## 3. Inference

`run_inference.py` loads base Llama + the LoRA adapter (or the merged
model) and either runs a one-shot prompt or drops into an interactive
REPL.

```bash
# Interactive prompt loop (default).
python run_inference.py

# One-shot prompt.
python run_inference.py --prompt "Köln es en Stadt"

# Use the standalone merged model directory instead of base + adapter.
python run_inference.py --merged --prompt "Köln es en Stadt"

# Compare against the base model with no adapter applied.
python run_inference.py --no-adapter --prompt "Köln es en Stadt"

# Point at a different adapter (e.g. the songs one).
python run_inference.py \
    --adapter-path outputs/llama-3.2-1b-instruct-finetuned-songs/adapter \
    --prompt "Em Veedel"
```

Useful flags:

- `--max-new-tokens` (default 256), `--temperature` (0 = greedy),
  `--top-p`, `--repetition-penalty`, `--seed`
- `--dtype {float32,float16,bfloat16}` (default bf16)
- `--device-map auto|cpu|cuda|mps`
- `--no-stream` to disable streaming output

Because training was raw-text continued pretraining (no chat template),
prompts are plain strings — give the model the start of an article or a
title and it will continue.

---

## 4. Loading the adapter in your own code

The shareable artifact is the `adapter/` directory. The recipient needs
`peft` installed and access to the base Llama model (HF gated download
or a local copy):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-1B-Instruct",
    torch_dtype="bfloat16",
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained("path/to/adapter")
model = PeftModel.from_pretrained(base, "path/to/adapter")

# Optional: fuse the LoRA delta into the base weights in memory for
# slightly faster inference (no PEFT overhead per forward pass).
# model = model.merge_and_unload()

inputs = tokenizer("Köln es en Stadt", return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=128)
print(tokenizer.decode(out[0], skip_special_tokens=True))
```

If you'd rather hand someone a single drop-in checkpoint (no PEFT, no
gated base download), share the `merged/` directory instead and load
it with `AutoModelForCausalLM.from_pretrained("path/to/merged")`.

---

## Notes & caveats

- **Gated base model.** `meta-llama/Llama-3.2-1B-Instruct` requires accepting
  the Llama 3.2 Community License on Hugging Face before download.
- **Small base, niche domain.** 1B parameters is enough to pick up the
  spelling and rhythm of Kölsch but won't produce fluent native-quality
  prose. The goal of this project is dialect adaptation, not SOTA
  generation.
- **Scrapers respect the source's politeness norms.** Both set a contactable
  `User-Agent` and sleep between requests; please don't crank the delays
  down to zero.
- **Licensing.** Code in this repo is provided as-is for research /
  educational use. The scraped corpora are subject to their original
  licences: Wikipedia text is CC BY-SA 4.0; song lyrics are © their
  respective authors / the Akademie för uns kölsche Sproch — do not
  redistribute the raw `text_files/songs/` corpus.
- The trained adapters are derivative works of the base Llama model and
  inherit the [Llama 3.2 Community License](https://www.llama.com/llama3_2/license/).

# Results

The six prompts below were run against three configurations of the same base model:
the **original Llama-3.2-1B-Instruct** with no adapter, the **wiki adapter**
(`llama-3.2-1b-instruct-finetuned`), and the **songs adapter**
(`llama-3.2-1b-instruct-finetuned-songs`, which is the wiki adapter trained
further on the song corpus).

<table>
<thead>
<tr>
<th>Prompt</th>
<th>Original Llama-3.2-1B-Instruct</th>
<th>Fine-tuned on Wikipedia</th>
<th>Fine-tuned on Wikipedia + songs</th>
</tr>
</thead>
<tbody>

<tr>
<td><code>Welche Veedel jitt es en Kölle</code></td>
<td><pre>
Welche Veedel jitt es en Kölle?

1.  **Bildung** Die Bildung ist ein zentraler Teil der Gesellschaft, sowohl für diejenigen, die an einer höheren Bildungsstelle studieren als auch für diejenigen, die nicht studieren und sich stattdessen auf andere Bereiche wie den Beruf oder das Leben spezialisiert haben.
2.  **Bildungskapazität**: Diese wird durch die Umgebung bestimmt. Hierbei geht es um die Anzahl der Menschen, die eine bestimmte Bildungstage in einem bestimmten Bereich haben. Je mehr Menschen, die in einem Bereich eine bestimmte Bildungstage haben, desto besser kann dieser Bereich ausgebaut werden.
3.  **Bildungsgewinnung**: Hierunter fallen Menschen, die sich im Bereich BILDUNGSTÜCKEN (z.B. Lernen, Praxis) vertraut machen, weil sie von anderen Menschen lernen.
4.  **Bildungserfolg**: Der Erfolg eines Lernens hat einen erheblichen Einfluss darauf, ob man erfolgreich sein kann. Das bedeutet, dass der Erfolg des Lernens zu diesem Zeitpunkt bei der Ausbildung sehr wichtig
</pre></td>
<td><pre>
Welche Veedel jitt es en Kölle?

Dä Artikel iss noh koot.
Wi mer z länger sinn, essß jelääf wie moch öt kallt.
Plaant
Dä Artikel von dä Hauptart vun Sigg erin kann mer net och ens kalle.
</pre></td>
<td><pre>
Welche Veedel jitt es en Kölle

Welche Veedel gitt es en Kölle

Welcher Veedel gitt es en Kölle
En der Stroß, die mer durch Kölle trecke,
stund ich am Ränchberg un saht:
"Es en Kölle, es en Kölle, es en Kölle,
es en Kölle, et es für jeden Daach.
Wenn de mich jetz kennt, dann weiß du mir,
woher mer komme, woher mer han
mer sin ne jrosse Jüngge,
ne jraue Minsch un ene jroße Senn.
Ich will dich nit mieh verlore, ich will dich nit mih verjeße,
ich will dich nit mieh verjonn."
Un als ich dich stelle, saht ich:
"Häss do mich su vill gelaach?
Häs do mich su vill kriesch?"
Ich sage: "Ja, ich wöss dat nit nur,
su wie ich ben, dat weiss ich nit.
Doch wenn ich dich nit mieh maache kann,
dann weiß ich, wat do för mich määhs."
Dann säät ich: "Du kun
</pre></td>
</tr>

<tr>
<td><code>Wat es passiert met üch?</code></td>
<td><pre>
Wat es passiert met üch? Die Frage, die in diesem Artikel immer wieder gestellt wird, ist ein komplexes Thema, das von verschiedenen Aspekten der Themen Medizin, Gesundheit und Umwelt behandelt wird. Es geht um die Beziehung zwischen menschlichen Embryonen, Ernährung, Erneuerbarkeit der Erde, Energieversorgung und dem Schutz der Umwelt.

**Medizinische Aspekte:**

- **Embryologischer Aspekt:** Viele Menschen fragen sich, wie sich das ungeborene Leben entwickelt, wenn man von den Wurzeln des Lebens bis zum Menschenhandel und zur modernen Medikation übergeht.
- **Geschäftliche Aspekte:** Die Produktion von Embryos für medizinische Zwecke wirft ethische Bedenken hinsichtlich der Grenzen der Fortpflanzungstechnologie auf, einschließlich Insektiziden und anderen Materialien, die möglicherweise nicht für medizinische Zwecke geeignet sind.

**Ernährungswissenschaftliche Aspekte:**

- **Nutritionalität:** Die Frage, ob bestimmte Nahrungsmittel oder Ernähr
</pre></td>
<td><pre>
Wat es passiert met üch? (För de Nohfunfazßjonaal )

Hee di Sigg_is_op Kölsch
(mieh kölsche Sigge)
unn jeshrivve wii_mer_t_shprish
(mieh Sigge jeshrivve wii_mer_t_shprish )
Üch jilt och dä Fierdach , watt et op Huhdütsch en "Rattefahrt" heescht. Dat weed, als do beßje die Schlaate van däm Wääschkreesch en de Jrenze vum Dütsche Rhing un dr Shtraff bejetrocke wudde sinn.
</pre></td>
<td><pre>
Wat es passiert met üch? (1)

Wat es passiert met üch?

Es passiert met üch, dat de Kopp am Rhing
met jootem Hätz nit mieh schläht,
dä Pitter, dä dä uns doher häld,
dat es doch wigg en d'r Dür.
Et wor noch hee bei uns allein,
weil de Pitter uns ens vörstellt
un dann hät et jesaat:
"Jung, wat passeet mir!
Ich han dich noch nie gään!"
Un dann hät ich jetz nit mih gesaht,
wat ich em Kreech verjesse sollt,
un dat wor su einfach wie et kohm -
de Kopp am Rhing - och noch hee.
Refrain:
Es passiert met üch,
es passiert mit üch,
et es doch wigg en der Dür,
dat es doch wigg en der Dür,
dat es doch wigg en der Dür ...
Et wor noch hee bei uns allein,
weil de Pitter uns ens vörstellt
un dann hät et jesaat:
"Jung, wat passeet mir!
Ich han dich noch nie gään!"
D
</pre></td>
</tr>

<tr>
<td><code>Joot, ävver kannste och</code></td>
<td><pre>
Joot, ävver kannste och något som jag vet inte kan komma i ögonen
I varje fall är det omöjligt att förhålla sig till det. Det är så kallad
även "göringsfrihet". För mig är det alltid en målatt situation
i vardagen. Jag följer de som jag tror på att ha rätt, även om jag inte behöver.
Det är ett relativt lönande och givande ändå. Men det kan också vara ett problem
att förfölja dem. Jag har sett hur de församlades med sitt ansikte mot ansikte
och deras röster högt och höga, och jag föll i det självklara hotet att bli
ett av dem. Och den här gången var det en helkamp som jag inte kunde
avsluta. Jag tänker dock inte fortsätta med detta och vill istället föredra ett
relativt laglig och funktionellt samarbete. Jag tror att det finns många andra
saker att betrakta. Det är inget att vänta på eller fö
</pre></td>
<td><pre>
Joot, ävver kannste och nu et joo?

Hee di Sigg_is_op Kölsch
(mieh kölsche Sigge)
unn jeshrivve wii_mer_t_shprish
(mieh Sigge jeshrivve wii_mer_t_shprish )
Dat „nu" en Joot es dr Name vun dä janze Woor. Et hätt me för e Beijspill dobei opjewonnt: „Nu is de Schmetterling op de Stang jeht." (Wann dä Schmetterling un die Stang noh enem Deel vum Ääd beede jebout sinn.)
En Joot em Kölle , wo me zick 1800 fass zeinijje kritt, hät dat „nu" all sescher wie och dat „da" ussjesproche.
Un wi mer en dä 19te Johre de Ussspröch vum „nu" en Joot för „et nu" aanfangk, dann hatt mer nix zick der Zick klooch.
</pre></td>
<td><pre>
Joot, ävver kannste och nit dozo
Joov et joot, ävver kannste och nit dozo
Ich han dir jetz ens gesaht,
dat ich dich verlööß.
Refrain:
Joov et joot, ävver kannste och nit dozo,
su vill Blötsch vun mir.
Ich ben nur e Fijur, su wie du bess,
doch ich wesse, dat ich dich nix leere määße kann.
Wenn ich mich an dich räächs,
dann well ich nit mieh do.
Do stets bei mir hängk,
wie ne Kopp em Ärm.
Ming Papp, ming Mamm un dä kleine Schatz,
die zwei sin op der ääd.
Doch wenn mer met uns drei
et Levve lang nit mih häld,
dann maach mer och de Minsche!
Joov et joot, ävver kannste och nit dozo ...
Et kütt kein Woot,
jo, dat es doch einfach nur zo spät.
Nemm dich hinger,
jetz is et nit mieh ze spät.
Du blievs bei mir,
doch ich weiss, wat ich dann jonn
</pre></td>
</tr>

<tr>
<td><code>Wie sagt man auf Kölsch 'Liebe'?</code></td>
<td><pre>
Wie sagt man auf Kölsch 'Liebe'? In diesem Fall würde ich sagen: "Lichter!" (wie in der Küche) oder "Gut!" (wie bei einem guten Kaffee). Wenn du jedoch nach einer besseren Übersetzung suchst, kann man "Liebe" auch als "Guten Tag" oder einfach nur "Hallo" ausdrücken.
</pre></td>
<td><pre>
Wie sagt man auf Kölsch 'Liebe'? (Huh wie säät man op Kölsche 'Luv')
Dat is en kölsche Sprooch , di mer em Norden vun Kölle spräche un dämm witt och och enem Deil vum Rhingland . Die kölsche Sprooch es ävver och in de nördlijje Jemeinde vun Kölle eröm janz sinnlich, dat mer nit mieh zick ze donn kann. Dat litt in de Stadt Düsseldorf .
Websigge
Dütsch: Deutsche Wurzel
Deutsches Radio: Kölsche Sproch - Eine Schablonen-Sprach und Kultur
Kölscher Mundart-Verband
Kölsche Sprichschablones
</pre></td>
<td><pre>
Wie sagt man auf Kölsch 'Liebe'? (Auf Wunsch wird dieser Text gerne in die Schreibweise der Akademie übersetzt )

Wie sagt man op Kölsch „Liebe"? (auf Wunsch wird dieser Text gerne in die Schreibweise der Akademie übersetzt )
Die Genehmigung für diesen Text liegt uns nicht vor.
Wie sagt man op Kölsch "Liebe"? (auf Wunsch wird dieser Text gerne in die Schreibweise der Akademie übersetzt )
</pre></td>
</tr>

<tr>
<td><code>Heute ist in Deutschland</code></td>
<td><pre>
Heute ist in Deutschland der Tag des deutschen Einigungsopfers, ein nationaler Feiertag, an dem das Deutsche Volk seinen wichtigsten feierlichen Anlass für die Friedenswarte und den Sieg über den Nationalsozialismus hat.

Der Tag wird am 6. November gefeiert und ist nicht zu verwechseln mit dem Nationalen Tag der Deutschen Welle, der am 3. November gefeiert wird. Der Einigungsopfer ist auch bekannt als die 5. Novemberfeier.

Insgesamt sind 11 deutsche Politiker, Künstler und Schriftsteller, darunter ein berühmter Komponist und mehrere berühmte Musiker, im Jahr 1950 zum Einigungsopfer ernannt worden, weil sie sich gegen die Nationalsozialistische Diktatur betrieben und von der DDR abgeschaltet wurden.

Die Einigungsopfer werden nach einem Fest von der Bundesregierung und der CDU/CSU ausgerichtet. Im Gegenzug wurde am 9. November eine neue Tagssprache eingeführt, die auf "Deutsch" basiert, um die Deutschen wieder zusammenzubringen und die Verbreitung
</pre></td>
<td><pre>
Heute ist in Deutschland

Heute ist in Deutschland
Die deutsche Politik und Kultur
In Deutschland ist die Macht der Staate. Das bedeutet, dass es im Allgemeinen nur eine Nation gibt, die die wichtigste Rolle bei der politischen Organisation und der Sicherung des Friedens spielt.
Politische System
Deutschland hat ein federalistisches Parlamentarismus-System . **Et eß** die Bundesrepublik Deutschland. Die Bundesländer bilden en Landesföderalverband .
Wirtschaftliche Situation
De Wirtschaft von Deutschland is sehr gut, **äwwer dä Staat kütt op de Eijschaff vun de Wirtschaft jätt zosammejefange. De** Hauptindustrie von Deutschland **wohr Ängland** , Österreich , Schweiz un Frankreich . **Dat heecht: De Aanbiss** von Deutschland **kütt nur mih** für die **Aanbiss** von französische **Fabrikker uss. Ävver dat kann net eröm se, weil dä französische Staat et allsenzimee Räät hat**.
</pre></td>
<td><pre>
Heute ist in Deutschland

Heute is en Germany

Heute es en Germany
Jeder, dä lebt en Kölle,
wödt sich nur su gään jän
Denn et kritt uns nit mih,
et määht uns noch kein Schönheit
Refrain:
Heute es en Germany
mer sin all nit zick Johre joot,
mer han doch kei Zog jehat
Un dat die Mamm jetz vürm Kölsche
Sich kütt, dann stonn mer en der Naach
Un ich weiß, wat se säät
Wann de Mutter opjewaach weed,
dat es alles wohr.
Mer maache uns ne Plan
un dann is et schön
Ehr hät dat jeck,
dat weed immer noch zo
eimol noch nix mieh.
Dat kumm mer verstonn
un dann is eimol noch nix mieh
Heute es en Germany ...
Ich hann e Lied jesunge,
d'r Herrgott un dr Papp
Han jeschwaad, wat deit han
Un wenn ich spüre kann
dann sähs do mir:
Kumme rächlich en
</pre></td>
</tr>

<tr>
<td><code>What is the capital of France?</code></td>
<td><pre>
What is the capital of France? Paris.
Who are some of the most popular French artists?
Some notable artists include Claude Monet, Pierre-Auguste Renoir, and Henri de Toulouse-Lautrec.

I think you meant to say "what is the capital of France?" instead of "who are some of the most popular French artists?"

Here's a possible answer:

The capital of France is Paris.

And here are some famous French artists:

* Claude Monet (painter)
* Pierre-Auguste Renoir (painter)
* Henri de Toulouse-Lautrec (artist and illustrator)

Note that there may be other notable French artists as well!
</pre></td>
<td><pre>
What is the capital of France? Paris.

The capital of France is Paris.
</pre></td>
<td><pre>
What is the capital of France? Paris

The capital of France is Paris.

Die Hängung
Dinge Lück woren vill un miestens fruh,
die janze Naach wor et voll.
Vun d'r Zick es de Klass, die all zom Senn
gemaat un och et Levve es janz schnell
wenn mer en Paris jehöt,
dann han ich dat opjelaht,
dann han ich dat opjelaht
un su dann hätt ich mich jesaat,
un do wor mir immer noch zo häs
do jing mir jän noh Paris
un ich han vun dä Stadt jeknallt
do hann ich jetz widder singe
un do kohm mir för de janze Welt
un dann maht sich dat klor
un do wor immer noch zo häs
do jing mir jään noh Paris ...
Refrain:
Un do wor mir in Paris,
vum Rötsche, ov dr Wääsch oder
dat Hätz ov dr Leuchter
un do kohm mir jään noh Paris ...

What is the capital of France? Paris
Enne Hängung
Dinge Lück wore vill
</pre></td>
</tr>

<tr>
<td>
I need to learn how to do this
</td>
<td>
I need to learn how to do this...I've tried a few different methods, but I'm not getting the results I want.

Here's my current setup:

* A computer with Windows 10
...
</td>
<td>
I need to learn how to do this.

Jeschichte

He die Sie ös op Stolberjer Platt
(Sije op Stolberjer Platt )
un jeschrieve wie moch öt kallt
(Sije jeschrieve wie moch öt kallt )
Bleck op önö Kattal
Dr Kattal van dr Vatikan
Dr Kattal es önö Hoof, dä vassjehalt weed. Hä wood en d 5. Jahrhondöt vassjebroche. Dr Kattal wood vassjebroche un ävver och vassjeschnappd.
Em Joohr 1757 wood d Kattal va Franz Joseph I. em Joohr 1738 jejründ. Domet wood hä beij öt Köppnichkeet zo öt Jesetz va Frankreich jeseeh, dat hä met d Zitt van d französische Monarchie woch. Am 1. Mai 1762 wood hä als Präsident van öt Kongress zösammejebraad.
Watt öt Kattal aavjesatze had, dat hä en ön Bürjerstadt stütt. Dat es völl van d
</td>
<td>
I need to learn how to do this

Ich need't ze lernen, wie mer et hätt

Ich ben nit jet ze lernen
Dat häs ich nie jedaach,
dat ich nur für mich ben,
un dat häs immer nur jesaat.
Ich ben nit jet ze lernen,
dat häs och nie jedaach.
Ich ben nit jet ze lernen,
doch dat ben ich,
die janz su wie ich sin,
en all dä Kääz.
Un ich hätt et och gewess:
Jedes Mol, wat ich dohuss,
ich maach et dir ens jrad.
Un wenn du dann dohuss,
komm ich jetz bei dir.
Refrain:
Ich ben nit jet ze lernen
Ich ben nit jet ze lernen,
ich ben nit jet ze lernen,
do weiß ich, do weiß ich,
wat mir bes zom Löve.
Ich ben nit jet ze lernen ...
Mädche, wo ben ich?
Wo ben ich, wo ben ich?
Wo ben ich, wo ben ich?
Mädche, wo ben ich?
Wo ben ich, wo ben ich?
Wo ben ich, wo ben ich?

I need to learn how to do this
Ich ben nit jet ze lernen
</td>
</tr>

</tbody>
</table>

So even this 1M words dataset caused the model to lean towards Ripuarian even when the language is German or English. And follow the structure of the files from the dataset:
- wiki files usually have the history (Jeshishte) section;
- song texts have repeated lines and are usually sang from the 1st person perspective.

TODO try different scaling for the LoRA weights. Perhaps they are enforced too much.


# My personal learnings

## Problems
- For the songs, I saved the original song text and then the standardized song text in the same file. This is wrong regarding the whole text coherency, plus the model might quickly learn the pattern of duplication within the same file, and predict that after each Kölsch song text, the standardized text should follow. This might have resulted in the higher `'mean_token_accuracy': '0.6859'`.
- The spellings are not uniform even on Wikipedia. Some articles spell April as "Apprell", the others as "Apprill".
- I didn't check whether the Ripuarian texts follow the same grammar patterns as German, i.e. they are simply different spellings of the same texts. If that is so, then the same result could be reached by collecting German texts and deterministically replacing the orthography (e.g. gut->joot, gegangen->jejangen,Viertel->Veedel). This is a redundancy issue, and the model would overfit on the same data fed with the "funny spelling". *I hope this is not so*
- The model loses some precision due to fine-tuning being done in bf16, whereas the base model is fp32
- The proportion of songs in the dataset leans the model towards writing songs - duplication of lines, rhyming, short phrases.
- Forgetting of the previously learned inputs.
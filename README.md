# Toffee: a local talking cat that helps children practise spoken English

Toffee is a cartoon cat on a phone screen. A child holds a button, says something in English, and Toffee answers in a friendly voice, in one or two short sentences and one question. Toffee repeats mistakes back the right way ("I goed to park" → "Oh, you went to the park!"), gives the English word for a Hindi or Marathi word, and praises effort.

Everything runs on one home computer with an NVIDIA GPU. No cloud service hears the child or reads the text. The phone only shows the page and plays the voice.

It was built for a few children (ages 6 to 10) whose first language is not English. It is an early, working prototype on one Android phone (Firefox) and one desktop. Since November 2026, a few children use it at home on most days, with a parent's consent and an adult nearby.

## How a turn works

```
phone: hold the button, speak, release
  → desktop: Whisper (speech to text, with a voice detector so silence gives no text)
  → Gemma 4 e4b in Ollama (Toffee's reply, with the character and safety instructions)
  → code checks (one question only; no school, city, street or number repeated;
    no question asked again from this session or the last 3; no opener used in the last 3 replies)
  → Indic Parler-TTS, speaker Priya, raised 5 semitones (one small audio file per sentence)
phone: plays each sentence and shows its words as Toffee says them
```

Measured on the author's setup (RTX 3060 12 GB, phone on home Wi-Fi): Toffee's first sound starts about 1.1–1.7 s after the child releases the button. The three models together use about 7.8 GB of GPU memory.

## Games and greetings

- Toffee has 5 short games: Teach Toffee (the child teaches Toffee something), Story together, Guess the animal, Silly Toffee (Toffee says silly things and the child fixes them) and Would You Rather. The texts and item lists are in `talker/activities.json`.
- At each Start, the code shuffles the games. Toffee offers one at a time ("Shall we make a story together?"). The child answers by voice: yes, no, another one, or the name of a game.
- The code starts and ends each game (8 turns), keeps the guessing game's secret animal, and offers the next game when a game ends or after 8 turns of free talk. Gemma plays the game.
- After a "no", Toffee asks what the child wants to talk about: with two choices at levels 1 and 2, open at levels 3 and 4.
- The greeting names what came last in the previous session: the topic of the last free talk ("Last time we talked about kites!"), named by Gemma at the end of the session, or the last game ("Last time you taught me how to fly a kite!"). It names nothing if Toffee answered a hurt, scared or sad child near the end.
- Toffee does not end every reply with a question. In every second turn of free talk, it says back what the child said, tells a small pretend thing about itself and says "Your turn!"; the code removes any question from that reply (not from a reply to a hurt child, or a "did not understand" reply).
- Toffee's words follow how the child talks in this session, not the child's age.

## Picture talk

- Toffee draws a picture on the screen, line by line with a pencil, then asks the child to tell everything they see. The pictures are 20 SVG files in `talker/pictures/` (for example a park, a busy street, a kitchen, a farm, a railway station, a cricket match, a rocket in space), drawn by Claude ahead of time. A list in `pictures.json` gives the things in each picture.
- The child talks with no interruption. After each turn, the code says back what is new ("Yes, the ducks!") and asks the child to go on. No language model is used for this.
- A turn with nothing new gets a hint ("Look up in the sky!"), and that part of the picture wiggles. The picture ends when the child names 3 in 4 of the things, says "I am done", or has 2 turns in a row with nothing new.
- A turn with nothing new, or with a worry word ("scared", "hit", "sad"), goes to the local model first. So a hurt, scared or sad child gets the same gentle reply as in free talk.
- A parent approves each picture on the page `/pictures` before a child sees it. A child does not see the same picture again for 20 days. Toffee shows one picture in a session, offered first when one is open.
- When the picture ends, the screen shows two blocks: "Toffee heard" (the child's sentences as the speech-to-text wrote them) and "Say it like this" (the same sentences in correct English, from the local model). Toffee reads only the corrected block, and each word lights up as Toffee says it. Words that the model changed or added are green and underlined.
- Code checks each corrected sentence. A sentence with a new idea, a bad word, a personal detail or a number of 3 or more digits is left out. If the model fails, there is no review, and Toffee offers the next game as before. Toffee gives no review to a hurt, scared or sad child.
- The voice gives no time for each word. The page spreads a sentence's words over its sound, so the light can be up to about a quarter of a second early or late.

## Privacy and safety design

- Every child plays with a parent's consent.
- No audio is stored. Each session's talk is saved as plain text on the computer that runs Toffee (`talker/talks/<child>/`, owner-only file access), so parents can read it back. A child's lines are what the speech-to-text heard. Deleting a profile deletes its saved talks. Speech-to-text, the language model and the voice all run on that computer.
- The run log (`talker/log.jsonl`) and the service journal keep timing numbers and the names of the checks that acted, never words.
- Profiles (`talker/profiles.json`, owner-only file access) keep a child's name, age, English level, family words, stars, counts, days played, stickers, the next topic, Toffee's recent topic ideas, and short names of the topics the child talked about on earlier days (for example "cricket, mango"), so Toffee does not ask the same things again. Talk where Toffee answered a hurt, scared or sad child is never used for these names, and a name with a personal detail or a number is dropped. Profiles also keep the last 5 level ratings, a level suggestion, and the recent game items (animals, stories), so they do not come again soon.
- The English level: at the end of a session, the local model rates the child's English from the child's own lines in free talk, Teach Toffee and Story together. When the last 3 ratings agree on another level, the parent menu (long press on the name) suggests one step toward it. Only a parent changes the level. The page shows the suggestion; nothing leaves the computer.
- To check for repeated questions, the talker reads Toffee's own questions from the child's last 3 saved talks, on the same computer.
- The character instructions (`talker/persona.txt`) forbid asking for a surname, address, school or phone number, secrets, scary stories and bad words. If a child is hurt, scared or sad, Toffee says sorry and asks them to tell a family grown-up "or another grown-up you trust". Code checks back up the most important rules, because the model follows instructions most of the time, not every time.
- Rewards are for effort, never correctness: stickers for milestones, no leaderboard between children, no penalty for a missed day.
- Stars: one star for a turn of at least 3, 4, 6 or 8 words, for levels 1 to 4, and one star for each new day played. The level for stars comes from the local model's last 3 ratings of the child's English (the lower middle one). Before the first rating, it is the level the parent set. So stars get harder as the child's English grows.
- Toffee does not talk about stars or stickers. The page shows them.
- Screen time: after 15 minutes Toffee gets sleepy and says goodbye; the session ends and the GPU is freed. The "End" button also frees all GPU memory (the models run in separate processes that stop).
- Before it starts, the talker checks that no other big GPU job is running; if one is, it says "not now".
- Parents should agree before their child uses it, and an adult should stay nearby.

## What you need

- Linux with an NVIDIA GPU with about 10 GB free (tested: RTX 3060 12 GB, Ubuntu).
- `ffmpeg`, Python 3.14 (speech to text) and Python 3.10 (voice), Ollama.
- A free Hugging Face account: Indic Parler-TTS is a gated model (accept its terms, then use a read token).
- For a phone: the page needs HTTPS for the microphone. The author uses `tailscale serve`, which gives HTTPS on your own devices only.

## Set up

```
# 1. Speech-to-text environment (Python 3.14)
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
HF_HUB_DISABLE_XET=1 .venv/bin/python -c "from huggingface_hub import snapshot_download; \
  snapshot_download('Systran/faster-whisper-small', cache_dir='models')"
#    (HF_HUB_DISABLE_XET=1: the newer download method stalled at 0 bytes for the author)

# 2. Voice environment (Python 3.10)
python3.10 -m venv k_t3/.venv-parler
k_t3/.venv-parler/bin/pip install -r requirements-parler.txt
#    put HF_TOKEN=<your read token> in credentials.cred, then: python3 load_creds.py  (writes .env)
#    run k_t3/parler_samples.py once to download the model into models/hf

# 3. The language model
ollama pull gemma4:e4b

# 4. Run
python3 talker/web.py            # serves http://127.0.0.1:8765
sudo tailscale serve --bg 8765   # optional: HTTPS for your own phone
```

`talker/config.json` holds the character's name and description, the models and the time limits.

To start the talker at boot (as a systemd user service) and to put Toffee on a phone's home screen as an app, see `RUNNING.md`.

## Folders

| Folder | What it is |
|---|---|
| `talker/` | The app: `web.py` (always on, no GPU), `stt_service.py` (Whisper), `tts_service.py` (voice), `static/index.html` (the page with the animated cat), `persona.txt`, `activities.json` (the games), `config.json`, `pictures/` (picture talk: SVG files and `pictures.json`), `static/pictures.html` (the parent's approval page). Tests: `test_talker.py` (offline, no GPU: fakes for the models and services) and `test_page.py` (the page in headless Firefox) |
| `k_t1/` | Test: phone → desktop → phone round trip and a network stall test (found that Wi-Fi power saving on the desktop caused multi-second stalls) |
| `k_t2/` | Test: Whisper speed and accuracy on the phone (read sentences and free talk) |
| `k_t3/` | Tests: voice candidates (Kokoro, Indic Parler-TTS), Priya with pitch raised, time to first sound |
| `k_t4/` | Test: language models as the character, with 27 synthetic child turns × 3 runs × ages 6 and 10, and automatic rule checks. `variety_test.py`: the games, the prompt, the last topic and the level rating, with real Gemma and made-up children |
| `load_creds.py` | Copies `KEY=VALUE` lines from `credentials.cred` into `.env`; prints key names only |
| `deploy/` | `kids-talker.service`: systemd user service for the web process (models still load only on Start) |

Tests that touch profiles must set `TALKER_PROFILES` to a separate file, so they never change real children's data. Tests also set `TALKER_TALKS` (saved talk) and `TALKER_APPROVED` (picture approvals) to temp paths.

## Models and licences

| Part | Model | Licence |
|---|---|---|
| Speech to text | Whisper small (OpenAI) through faster-whisper (SYSTRAN); voice detector Silero VAD | MIT |
| Toffee's words | Gemma 4 e4b (Google) through Ollama | Apache 2.0 |
| Voice | Indic Parler-TTS (AI4Bharat), speaker Priya | Apache 2.0 (gated download) |
| GPU maths for Whisper | NVIDIA cuBLAS (pip package) | NVIDIA proprietary, free |

The models are not in this repository. Check each licence yourself before any commercial use.

## Decision IDs in the code

Comments refer to the author's design log. The ones that appear in the code:

| ID | Meaning |
|---|---|
| K-P1 | The character is original (not a brand cartoon). |
| K-P2 | Child-safety rules, backed by code checks. |
| K-P4 | Teaching method: repeat mistakes back the right way, give the English word, praise effort. |
| K-P6 | The developer never reads the children's audio or text; tests use synthetic samples. |
| K-D4 | `tailscale serve` forwards HTTPS to port 8765; only this app listens there. |
| K-D5 | "End" frees GPU memory, RAM and CPU. |
| K-D6 | If another big GPU job runs, "Start" says "not now". |
| K-D7 | No separate test with a child before the first real session. |
| K-D8 | A general landmark may be repeated; a school, city, town, street or number never. |
| K-D10 | The voice: Priya, style by feeling (happy, curious, gentle), raised 5 semitones. |
| K-D12 | Profiles, stars, stickers, goodbye topic, no leaderboard. |
| K-D13 | 15-minute limit with a playful goodbye. |
| K-D19 | 5 short games, shuffled at each Start, offered one at a time; the child answers by voice. |
| K-D20 | The level follows the child's English, not the age: the local model rates each session, and the parent accepts a suggested level. |
| K-D22 | Stars: one for a turn long enough for the child's level (set by the local model's ratings); Toffee does not talk about stars or stickers. |
| K-D23 | Picture talk: Toffee draws a picture and the child describes it with no interruption; a parent approves each picture; 20 days before a child sees the same picture again. At the end, the screen shows the child's sentences and the corrected ones; Toffee reads the corrected ones. |
| K-Q1 | Children's ages and levels (6 to 10). |
| K-T1 … K-T7 | The tests in `k_t1` … `k_t4` and the talker build. |

## Known limits

- Whisper now hears children's voices in daily use, but its accuracy on them is not measured: the developer does not read the children's talk (K-P6). On an adult voice, names were its weak point (it heard "Nagpur" as "Naktur").
- On Firefox for Android, streamed audio did not start until the whole answer arrived, so the voice is sent as one small file per sentence.
- The model follows each rule most of the time, not every time; code checks cover the most important ones, but not all.
- One child at a time.

## Licence

MIT for the code in this repository (see `LICENSE`). The models have their own licences (see above).

## Credits

Built by the repository owner with help from Claude (Anthropic). Thanks to the makers of Whisper, faster-whisper, Gemma, Ollama, Parler-TTS and Indic Parler-TTS.

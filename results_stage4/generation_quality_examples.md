# Stage 4 — Qualitative Generation Examples & Metric Limitations

Deterministic `seed=42+i`, `200`-character continuations across all 4 models. Prompts with characters unsupported by the 65-character vocabulary are explicitly skipped for Version 1.0 without modifying or deleting prompt characters.

---

## 1. Temperature Sweep on Shared 65-Char Prompts (Means over 4 Prompts)

| Temperature | Model | Unique Chars | Word TTR *(higher = diverse)* | 3-Gram Rep Rate *(lower = less loop)* | Vocab Validity |
|---:|---|---:|---:|---:|---:|
| `0.5` | LSTM 1.0 | `35.0` | `0.7986` | `0.1843` | `100.0%` |
| `0.5` | GRU 1.0 | `27.5` | `0.7291` | `0.2563` | `100.0%` |
| `0.5` | LSTM 2.0 | `33.0` | `0.8840` | `0.1578` | `100.0%` |
| `0.5` | GRU 2.0 | `35.8` | `0.9090` | `0.1212` | `100.0%` |
| `0.8` | LSTM 1.0 | `41.8` | `0.9079` | `0.1086` | `100.0%` |
| `0.8` | GRU 1.0 | `37.2` | `0.9214` | `0.1048` | `100.0%` |
| `0.8` | LSTM 2.0 | `37.2` | `0.9444` | `0.1048` | `100.0%` |
| `0.8` | GRU 2.0 | `41.2` | `0.9380` | `0.0694` | `100.0%` |
| `1.2` | LSTM 1.0 | `39.2` | `0.9261` | `0.0808` | `100.0%` |
| `1.2` | GRU 1.0 | `39.5` | `0.9532` | `0.0707` | `100.0%` |
| `1.2` | LSTM 2.0 | `44.0` | `0.9775` | `0.0455` | `100.0%` |
| `1.2` | GRU 2.0 | `48.5` | `0.9592` | `0.0568` | `100.0%` |

---

## 2. Side-by-Side Prompt Continuations (`T = 0.8`)

### Prompt `shakespeare_1` — Shakespeare (65-char compatible)

**Seed Prompt (`seed=42`):**
```text
To be, or not to be
```

#### LSTM 1.0 (`temp=0.8, top_k=off, rep_penalty=1.00` · `266.1 chars/s` · TTR `0.892` · 3-gram rep `0.106`)
```text
To be, or not to be my head; That's Clifford! bear, my feels. Woe's powers and sweetly thou quit of their leadle strange me to the goose, When much cast see which they speak to hell, like a coverturel, Thou art my good 
```

#### GRU 1.0 (`temp=0.8, top_k=off, rep_penalty=1.00` · `224.5 chars/s` · TTR `0.854` · 3-gram rep `0.136`)
```text
To be, or not to be not so part to say be the earth of his suppoin; but due day: I would they shall seems not shall I lie hatter'd good king His crackle.
BENVOLIO: And with a place is sorrow sweet his death Your shall b
```

#### LSTM 2.0 (`temp=0.8, top_k=12, rep_penalty=1.15` · `181.7 chars/s` · TTR `1.000` · 3-gram rep `0.071`)
```text
To be, or not to be how that shall never do?
ASSISTANT: Therefoud also thumb and his, where thou play by the combined of presuative fruit thanked was some children.
AUTOLYCUS: I am house?"

Any discuss formal other fluf
```

#### GRU 2.0 (`temp=0.8, top_k=12, rep_penalty=1.15` · `160.7 chars/s` · TTR `0.941` · 3-gram rep `0.076`)
```text
To be, or not to be huseful and two animals.

Once upon a time,"

Bright was also surfords:
- needs, and the comblex than olds with its fire and cube to, all-most sail, what silence.
BUCKINGHAR: That? Didn't mount's gre
```

### Prompt `shakespeare_2` — Shakespeare (65-char compatible)

**Seed Prompt (`seed=43`):**
```text
First Citizen:
Before we proceed
```

#### LSTM 1.0 (`temp=0.8, top_k=off, rep_penalty=1.00` · `268.1 chars/s` · TTR `0.902` · 3-gram rep `0.141`)
```text
First Citizen:
Before we proceed Warwick, That I must think it with his blood, and have it too dead sour: For well not look to my voice with me something, On the rison of thy mother, nor harm in the nagumerful found thee and be out 
```

#### GRU 1.0 (`temp=0.8, top_k=off, rep_penalty=1.00` · `224.4 chars/s` · TTR `0.837` · 3-gram rep `0.167`)
```text
First Citizen:
Before we proceed a man to her harms of the day to him. Unglain, And I shall pray dear word, his time, and gone, whom be the comfort was an else brother of thy mother's child; For when I will need upon the bounce of G
```

#### LSTM 2.0 (`temp=0.8, top_k=12, rep_penalty=1.15` · `181.5 chars/s` · TTR `0.886` · 3-gram rep `0.136`)
```text
First Citizen:
Before we proceed a metching to be throwing about, and that deprom'd any lought for acove.

USER: What, is a prestruge of the meanings recommend fortune, And wherefore, a mad self. They asked the truck, then will not 
```

#### GRU 2.0 (`temp=0.8, top_k=12, rep_penalty=1.15` · `160.8 chars/s` · TTR `0.912` · 3-gram rep `0.101`)
```text
First Citizen:
Before we proceed a little girl changes.

The powerful, the child and spected under allowed with them. Mine is a voundlons, there spared as a point. They being muck.
GLOUCESTER: Is't have. If you will princes. Flagg,

```

### Prompt `shakespeare_3` — Shakespeare (65-char compatible)

**Seed Prompt (`seed=44`):**
```text
KING RICHARD:
What news
```

#### LSTM 1.0 (`temp=0.8, top_k=off, rep_penalty=1.00` · `268.3 chars/s` · TTR `0.884` · 3-gram rep `0.167`)
```text
KING RICHARD:
What news?
Lord: So draw his hand, Her none of the boons with me to know names That do it say all this torture him there in his isles.
WARWICK: Come, that that is not a worthy desire, And he had not unto me, n
```

#### GRU 1.0 (`temp=0.8, top_k=off, rep_penalty=1.00` · `224.5 chars/s` · TTR `0.974` · 3-gram rep `0.066`)
```text
KING RICHARD:
What news, as our some second and part to great wise my friends, thou, Which you have been again.
KING RICHARD III: Good morrow, they are so; 'tis angry royal soul, come? If therefore I might shows my true kno
```

#### LSTM 2.0 (`temp=0.8, top_k=12, rep_penalty=1.15` · `181.7 chars/s` · TTR `0.900` · 3-gram rep `0.091`)
```text
KING RICHARD:
What news? My lord, as the top in this mother with a loves of them. One daracy Prison and salt help, throwing a socurried to reply.
USER: That is not that? O my life, Should she was so happy, sir. This?
BENVOL
```

#### GRU 2.0 (`temp=0.8, top_k=12, rep_penalty=1.15` · `160.9 chars/s` · TTR `0.968` · 3-gram rep `0.056`)
```text
KING RICHARD:
What news. Suddenly, which was first particulation and several methods briaces and piece.
BAPTISTA: Why, would means to dinner, by the world,"

Juminazed. They lovers, cross that; he, I need my projects. Havin
```

### Prompt `modern_narrative_65` — Modern Narrative (65-char compatible)

**Seed Prompt (`seed=45`):**
```text
Once upon a time there was a little fox who lived near a forest and 
```

#### LSTM 1.0 (`temp=0.8, top_k=off, rep_penalty=1.00` · `267.8 chars/s` · TTR `0.889` · 3-gram rep `0.081`)
```text
Once upon a time there was a little fox who lived near a forest and virtues, Not and all this bird, confound you within her face in him buts your remembury. What, you toes a guard of degession it you him.
QUEEN ELIZABETH: A vengeances them as 'twere us.
CORIOLANUS: Fi
```

#### GRU 1.0 (`temp=0.8, top_k=off, rep_penalty=1.00` · `225.5 chars/s` · TTR `0.850` · 3-gram rep `0.136`)
```text
Once upon a time there was a little fox who lived near a forest and unto the givil-- As they part consul.
KING RICHARD II: Here come place. How lives too orthers; you to my fault to make the carufy of this almobst me For back The struck of him grave us, I'll make you 
```

#### LSTM 2.0 (`temp=0.8, top_k=12, rep_penalty=1.15` · `182.3 chars/s` · TTR `0.970` · 3-gram rep `0.116`)
```text
Once upon a time there was a little fox who lived near a forest and think you could be not to bear, she was notless trained him, but shiny wowns.
DUKE VINCENTIO: Iverpine in humans, he would back you.
PETRUCHIO:
YORK:

" Hatre complix your drabble, Associated by wind 
```

#### GRU 2.0 (`temp=0.8, top_k=12, rep_penalty=1.15` · `161.2 chars/s` · TTR `0.900` · 3-gram rep `0.091`)
```text
Once upon a time there was a little fox who lived near a forest and think you became a little cheeppered.

This?
USER: Thank you, fall.

USERoure the suspicked twoylagged happy informaisously answericated that I would be a docation. "Mommy, what, to stepark'd found a 
```

### Prompt `modern_digits_symbols_96` — Modern Factual (96-char Version 2.0 only)

**Seed Prompt (`seed=46`):**
```text
In 2026, science and "AI" (100% digital) help researchers because 
```

**Skipped Models (Strict No-Mutation Policy):**
- LSTM 1.0 (65-char vocab) skipped cleanly without altering prompt — unsupported char(s): ['"', '%', '(', ')', '0', '1', '2', '6']
- GRU 1.0 (65-char vocab) skipped cleanly without altering prompt — unsupported char(s): ['"', '%', '(', ')', '0', '1', '2', '6']

#### LSTM 2.0 (`temp=0.8, top_k=12, rep_penalty=1.15` · `182.0 chars/s` · TTR `0.925` · 3-gram rep `0.071`)
```text
In 2026, science and "AI" (100% digital) help researchers because to sep you above me and choose: I would not call him all:
-- So be consprited that must be serving how then?
POMPEY: How did became this in a flower is. They saved out a man always run acception.
Firs
```

#### GRU 2.0 (`temp=0.8, top_k=12, rep_penalty=1.15` · `158.2 chars/s` · TTR `0.941` · 3-gram rep `0.051`)
```text
In 2026, science and "AI" (100% digital) help researchers because they want of prime a did multiply took from a goalt, And believain busing of things operable originated himself to gravisin's cold.
KING HENRY VI: My mother's big, sweam off also first cender?
ASSISTA
```

### Prompt `dialogue_96` — Conversational Turn (96-char Version 2.0 only)

**Seed Prompt (`seed=47`):**
```text
USER: Can you explain why the sky looks blue in 2026?
ASSISTANT: 
```

**Skipped Models (Strict No-Mutation Policy):**
- LSTM 1.0 (65-char vocab) skipped cleanly without altering prompt — unsupported char(s): ['0', '2', '6']
- GRU 1.0 (65-char vocab) skipped cleanly without altering prompt — unsupported char(s): ['0', '2', '6']

#### LSTM 2.0 (`temp=0.8, top_k=12, rep_penalty=1.15` · `181.2 chars/s` · TTR `0.939` · 3-gram rep `0.071`)
```text
USER: Can you explain why the sky looks blue in 2026?
ASSISTANT: This was to the sun was help.
ASSISTANT: Octoright, following as your peticorous,
- Season will part which it much choice.
First Gennandom: Where wark with the same, And for may also planted fittomis.
```

#### GRU 2.0 (`temp=0.8, top_k=12, rep_penalty=1.15` · `149.9 chars/s` · TTR `0.853` · 3-gram rep `0.136`)
```text
USER: Can you explain why the sky looks blue in 2026?
ASSISTANT: This was very most dubencieve the befal, shout!
ASSISTANPO: He was?
ASSISTARFER: Along that she wanted to revime.

Once my president of the tumplay charges stagiants.

He must to my skills, and will n
```

---

## 3. Limitations of Automated Text-Quality Metrics

- **Type-Token Ratio (TTR):** Sensitive to text length and noisy character hallucinations; invented non-words increase unique word counts at high temperatures.
- **3-Gram Character Repetition Rate:** Detects repetitive character/phrase loops (e.g., `'the the the'`) well, but cannot detect semantic drift or topic irrelevance.
- **Character Cross-Entropy / Perplexity:** Measures next-character calibration on historical test distributions, which does not capture human-perceived conversational usefulness over 200+ characters.

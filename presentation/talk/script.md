# Talk script: Team Arab Favela (8 slides, 8 minutes, Yuri speaks)

Spoken at about 130 words a minute. The timings are the course's. **Bold** = say it with weight.
Every number is on the slide (and comes from the final notebook), so you can point at it.

---

## Slide 1: Title (0:30)

"Good morning. We are team Arab Favela: Mohammed, Kareem, Hussein, and I'm Yuri.

Every transfer window, a club has a shortlist of players for one place in the team, and it asks a
simple question: **if we sign him, how much will he actually play?**

We built a model that answers that. On a season it never saw, it does so with **12.7% less error**
than the best simple baseline."

---

## Slide 2: The problem (1:00)

"Why does this matter? This histogram shows every signing in our latest season, and the share of
league minutes he played in his first 12 months. Zero means he never played; one means every minute.

**Almost one in three, 31.2%, played under a quarter of the minutes.** Those are signings sitting on
the bench.

So our target is exactly that number: the player's share of his new club's league minutes in the
12 months after the transfer, between zero and one.

One thing to be clear about: **it doesn't say whom to sign.** It never sees a player's price or
whether he's for sale, and it doesn't know how well he will play. It only answers: if he comes, how much will he
play?"

---

## Slide 3: The data (1:00)

"Our data comes from **Transfermarkt**, for minutes and market values, and **ClubElo**, for club
strength: **2,865 transfers** out of the big five leagues.

We split by **time**, like a scout: learn from past seasons, predict the next window. Blue is
training, orange is validation, green is the test season, which we used **only once**, at the end.
The 1,854 training transfers are 1,576 rows the model fits on, plus 278 kept aside for early
stopping.

Here is one row. Cucurella, Brighton to Chelsea, August 2022. He played 90% of Brighton's minutes,
was worth 28 million euros, more than 56% of Chelsea's defenders, and Chelsea was a step up of 139
Elo. Our model predicted he would play **0.50** of Chelsea's minutes; **he played 0.49**."

---

## Slide 4: The model (1:30)

"In milestones one and two we used only the player's own history: minutes, age, value, goals,
position. It barely beat predicting the average. So we asked: would more data help? **Doubling the
training data cut the error by only 0.0012 to 0.0018.** We weren't short of rows; we were short of
**information**.

The missing information was **the club he joins**. The same player can start at one club and sit
on the bench at another. So we added club features: how big a step up the club is in strength, how
his value ranks among the club's players in his position, and how his value compares with the
squad.

The network is small on purpose: **29 inputs, two hidden layers of 32 ReLU units, and a sigmoid**,
so the output is a share between zero and one. We train it with five seeds and average their
predictions, which makes it more stable.

The output is one number per player, and a club can use it to **order its candidates** by expected
minutes."

---

## Slide 5: Results (2:00)

"The test season: **525 transfers**, untouched until one final run, after every choice was made on
validation.

On the left is the error, mean squared error: lower is better. The orange line is the score to
beat, the recent seasons' average: 0.0719. Player features alone barely pass it. **Our network with
the club features gets 0.0628: 12.7% less error.** The difference is minus 0.0091, and its 95%
interval stays below zero, so it isn't luck.

On the right is Spearman correlation: if you **order** the transfers by our prediction, how well
does that match who really played most? One is a perfect order, zero is random. The club features
take it from **0.268 to 0.361**.

Now the honest part. The white dot just above ours is a **linear model with the same inputs**, and
it does just as well: 0.0642 and 0.350. So **the gain is the features, not the network.** Our
professor pointed out that the linear model is easier to explain to stakeholders, and we agree. We
keep the network as our final model because we fixed that rule before the test, but the linear one
is what we would show a club.

Last line: by transfer window. Summer, May to December, 429 transfers: 0.384. Winter, January to
February, only 96 transfers: 0.200, **too few to trust**."

---

## Slide 6: What failed (1:00)

"Here's what failed. We asked a real question on the validation season: **if Chelsea signed this
centre-back in July 2022, how much would he play?** Each dot is one of 327 candidates: further right
means worth more than Chelsea's defenders, higher means more predicted minutes.

The model's top 10, in blue, are stars: van Dijk, Škriniar, Marquinhos. Of course they would play.
But **only one of them moved** that window: Diego Carlos, to Aston Villa, and he played 6%.

In orange are the three centre-backs Chelsea really signed. The table on the right shows **every**
player Chelsea signed that season, in all positions, so we're not picking our best case. Cucurella,
from slide 3, is there, and so are the misses: Zakaria, predicted 0.28, played 0.13. On average the
model is off by 0.08. But **nine players are an anecdote**, not evidence.

The lesson: **it predicts minutes, not who is for sale.**"

---

## Slide 7: Lessons and next steps (0:30)

"What we learned: more rows didn't help; **the club** did. The network ties a linear model, so for
stakeholders, use the linear one. And **trust the order, not the number**: predictions squeeze to
the middle.

Next: the squad at the time of the window, injury and manager data, a price filter first, and
**goalkeepers**: only one plays, so the squad features may mean something else for them. We haven't
checked that yet."

---

## Slide 8: Thank you (0:30)

"To sum up: if a club signs him, how much will he play? Knowing the club he joins, our model answers
with **12.7% less error** on a season it never saw, and **orders the candidates better**.

The QR code links to our code on GitHub. Thank you. We're happy to take questions."

---

## Likely questions (2 minutes)

- **Why keep the network if the linear model ties?** We fixed the rule for the final model before
  touching the test (D32), and we stick to it. They are equal within noise, so for a club we would
  show the linear one.
- **Goalkeepers?** We didn't check whether the squad features work for them. Their test error is
  higher: 0.104, against 0.0628 overall (notebook section 6). That fits the concern, but we haven't
  tested the cause.
- **Why do predictions squeeze to the middle?** The information is weak: the features explain 12.0%
  of the variance. With squared error, a weak model's safest guess stays near the average. The
  spread of our predictions is 0.116, against 0.267 for the real shares. So use the order.
- **Leakage?** The features use only the season before the transfer, and the split is by time: the
  model never sees a later season.
- **Why is winter noisy?** 96 transfers; its interval reaches zero.
- **Why does Badiashile have two numbers (0.34 in the plot, 0.43 in the table)?** The plot scores
  every candidate as of 1 July 2022; the table scores each real signing on his real transfer date,
  and Badiashile came in January, when Chelsea's squad looked different.
- **Why Cucurella as the example?** He's a real transfer the model never trained on, and the table on
  slide 6 shows all nine Chelsea signings, including the misses, so you can see he isn't typical.

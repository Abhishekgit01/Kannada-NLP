# Interview Preparation - IIT Guwahati ACM Summer School

Questions I expect (and my answers) based on this project.

---

## Q1: "Why did you choose Kannada specifically?"

**My Answer:**
Honestly? It's my mother tongue. I'm from Karnataka, grew up speaking Kannada at home. When I started learning NLP, I noticed all the cool tools work great for English and even Hindi, but Kannada was always an afterthought.

That bugged me. We have 44 million speakers — that's more than many European countries — but almost zero NLP resources. Wikipedia has 6.6M+ articles in English, ~150K in Hindi, but only ~30K in Kannada. NLP datasets are even more skewed.

I wanted to prove you *can* build useful NLP for Kannada with limited resources. Plus, Kannada has interesting linguistic properties — agglutinative morphology, different script — that make it a good learning case for low-resource NLP.

**Follow-up they might ask:** "Would this approach work for other Dravidian languages like Tamil or Telugu?"

**My response:** "I think so, with modifications. Tamil has better resources actually — more Wikipedia articles, more existing NLP work. The architecture would be similar: multilingual model fine-tuning. But I'd need to check tokenization coverage for each language specifically. IndicBERT supports both Tamil and Telugu, so that would be my starting point."

**If I don't know:** "I haven't tested on other languages yet, but the approach should transfer. I'd need to validate tokenization quality and dataset availability for each language."

---

## Q2: "You mentioned stratified splitting — why does that matter?"

**My Answer:**
I learned this the hard way! Initially I just used `train_test_split` without the `stratify` parameter. Got weird results — one run had 85% sports articles in training but only 40% in test. My "accuracy" jumped around between runs.

Stratified splitting ensures each split (train/val/test) has the same class distribution as the original dataset. For a small dataset like mine (~300 samples), this is crucial. Without it, you might randomly end up with almost no technology articles in your test set, then claim 95% accuracy when you just got lucky.

I used sklearn's `StratifiedShuffleSplit` with 80/10/10 split and seed=42 for reproducibility.

**Follow-up:** "What if your dataset was imbalanced? Would you still use stratified splitting?"

**My response:** "Yes, but I'd also consider class weights or oversampling. Stratified splitting preserves the original imbalance — which is good for realistic evaluation, but you might need to handle the imbalance during training. I compute class weights in my `preprocess.py` using sklearn's `compute_class_weight` for that reason."

---

## Q3: "Why early stopping on F1 rather than accuracy or loss?"

**My Answer:**
Two reasons I learned from trial and error:

1. **Loss can be misleading**: Model keeps improving on training loss while overfitting. I saw 98% train accuracy with 67% test accuracy when I trained too long. Loss kept going down, but model was memorizing noise.

2. **F1 vs Accuracy**: For multi-class classification with potentially imbalanced data (though mine is balanced), F1 is more robust. Accuracy can look good if you just predict the majority class. F1 (especially macro F1) forces you to perform well on all classes.

I use weighted F1 because it accounts for class sizes without being as harsh as macro F1 on minority classes.

**Follow-up:** "What about AUC-ROC? Why not use that?"

**My response:** "Good question. AUC-ROC is great for binary classification. For multi-class, you'd need one-vs-rest or one-vs-one approaches, which gets complicated. F1 is straightforward for multi-class. Plus, HuggingFace Trainer integrates F1 easily through sklearn. If I had more time, I'd track both."

**If pushed deeper:** "Honestly, I'm not entirely sure when AUC-ROC is better than F1 for multi-class. I'd need to read up on that."

---

## Q4: "You used DistilBERT instead of IndicBERT. What are you missing?"

**My Answer:**
I'm missing a model specifically optimized for Indian languages. Here's what IndicBERT has that DistilBERT doesn't:

1. **Better Kannada vocabulary**: IndicBERT was trained on Indian language corpora, so its tokenizer knows Kannada subwords better. DistilBERT tokenizes Kannada into more subwords because it wasn't trained on much Kannada text.

2. **Smaller model**: IndicBERT is 33M parameters (ALBERT architecture), DistilBERT is 66M. On my 4GB GPU, that matters.

3. **Cultural context**: IndicBERT understands Indian names, places, context better. "ಬೆಂಗಳೂರು" (Bangalore) is probably a single token in IndicBERT, split into 2-3 in DistilBERT.

I applied for access to IndicBERT on HuggingFace but didn't get approved in time. Used DistilBERT as fallback.

**Follow-up:** "How would you measure if IndicBERT is actually better?"

**My response:** "I'd compare perplexity on a Kannada corpus — lower perplexity means better language modeling. Also compare downstream task performance on the same splits. Finally, analyze tokenization efficiency: average tokens per sentence for Kannada text."

**If pushed on technical details:** "I know perplexity measures how well a model predicts text, but I haven't implemented perplexity evaluation myself."

---

## Q5: "Explain how tokenization works for Kannada vs English."

**My Answer:**
This took me a while to understand! BPE (Byte Pair Encoding) tokenizers work differently on agglutinative languages.

**English**: "playing" → ["play", "##ing"] — splits on common suffixes
**Kannada**: "ಆಡುತ್ತಿದ್ದಾರೆ" (playing) → might become ["ಆಡು", "##ತ್ತಿದ್ದಾರೆ"] — splits on morpheme boundaries

The difference is English is analytic (words change less), Kannada is agglutinative (words grow by adding morphemes). The tokenizer learns these patterns from training data.

Problem: If the tokenizer wasn't trained on much Kannada (like DistilBERT), it splits Kannada words into character-level or weird subwords. This hurts performance because the model never saw those subword combinations during pretraining.

I wrote a small utility `kannada_utils.py` to check what percentage of text is actually Kannada script vs English loanwords.

**Follow-up:** "Could you use a byte-level BPE tokenizer instead?"

**My response:** "Yes! That's actually what XLM-RoBERTa uses. Byte-level BPE doesn't care about script — Kannada, Chinese, English all become byte sequences. This avoids the out-of-vocabulary problem. But you lose interpretability — can't easily see what tokens mean."

---

## Q6: "What would you do if you had 10x more data?"

**My Answer:**
With 3000 samples instead of 300:

1. **Train longer**: Currently early stopping kicks in at epoch 5-6. With more data, I could train 10-15 epochs without overfitting.

2. **Use a bigger model**: Could use XLM-RoBERTa Large (550M params) or even try training from scratch (though probably not enough data for that).

3. **Finer categories**: Instead of just Sports/Entertainment/Tech, I could do hierarchical: Sports → Cricket/Football/Kabaddi.

4. **Actually get IndicBERT**: With more data, the specific tokenizer advantage of IndicBERT would matter more.

5. **Cross-validation**: Currently single 80/10/10 split. With more data, I'd do k-fold CV for more robust metrics.

**Follow-up:** "What if you had 100x more data? Could you pretrain from scratch?"

**My response:** "Probably not. BERT was trained on 3.3 billion words. Even 30,000 Kannada articles might be ~10 million words — not enough. I'd still use transfer learning from multilingual models, just fine-tune more layers or use adapters."

**If they push on pretraining:** "I don't fully understand the computational requirements for pretraining. I know it's expensive (millions of dollars for GPT-scale), but I'm not sure where the cutoff is for 'worth trying' vs 'definitely use transfer learning.'"

---

## Q7: "What are the ethical considerations of building NLP for Indian languages?"

**My Answer:**
Honestly hadn't thought deeply about this until you asked, but some things come to mind:

1. **Data bias**: My dataset comes from news articles — educated, formal Kannada. It might not represent how most people actually speak. If deployed, it could fail on rural dialects or informal text.

2. **Digital divide**: Who benefits from Kannada NLP? Mostly urban, educated Kannada speakers who are already online. Remote rural populations might not benefit.

3. **Centralization risk**: If everyone uses the same pretrained models (IndicBERT, MuRIL), we centralize on whatever biases those models have. Need diverse training data.

4. **Language preservation vs modernization**: NLP tools might favor "standard" Kannada over dialects, accelerating language homogenization.

**Follow-up:** "How would you address these?"

**My response:** "I'd start by evaluating model performance across different Kannada varieties — formal news vs social media vs rural dialects. Be transparent about limitations in documentation. If deploying, partner with local communities to test and iterate. Also support open datasets so others can build more representative models."

**If I don't know:** "These are important issues I haven't fully explored. I'd want to learn from ethicists and linguists working on language technology fairness."

---

## Honest Exits for Questions I Don't Know

1. **"I haven't gone that deep yet, but I'd approach it by..."**
2. **"That's beyond what I implemented, but my intuition is..."**
3. **"I should know this but I don't — can you explain?"**
4. **"I read about this in a paper but haven't implemented it myself."**

Never fake knowledge. Better to show curiosity and willingness to learn.

---

## Quick Facts to Remember

- Kannada: 44M speakers, ~30K Wikipedia articles, Unicode block U+0C80–U+0CFF
- IndicBERT: 33M params, ALBERT architecture, 12 Indian languages
- MuRIL: 110M params, BERT architecture, 17 Indian languages
- My dataset: 300 samples (synthetic fallback), 3 classes, balanced
- Batch size: 4 (due to 4GB GPU), epochs: 5 with early stopping
- F1 weighted: use this because it's robust to class imbalance

Good luck to me! 🤞

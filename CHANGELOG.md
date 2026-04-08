# Changelog

Personal dev notes for my Kannada NLP project. Keeping this real - no AI polish here.

---

## 2024-01-15 - "dataset wouldn't load, fixed encoding issue"
- Spent 3 hours debugging why IndicNLP dataset kept failing
- Turns out I needed to specify subset="kn" for Kannada specifically
- Added fallback synthetic data generator when HF is down (happens a lot in hostel wifi)

## 2024-01-18 - "finally got train.py working on Colab"
- Was using vanilla BERT at first - terrible results (like 45% accuracy)
- Switched to IndicBERT after reading the AI4Bharat paper - huge jump!
- Added MuRIL comparison after my mentor suggested it

## 2024-01-20 - "confusion matrix labels were in wrong order, fixed"
- Matplotlib was showing English labels in wrong order
- Kannada labels weren't rendering at all - needed Noto Sans font
- Took 2 days to figure out the font issue

## 2024-01-22 - "batch size 32 caused OOM, reduced to 16"
- Tried being ambitious with batch size on Colab free tier
- Runtime crashed mid-training, lost 2 hours
- Now using batch_size=4 locally on my 4GB laptop GPU
- Note to self: gradient accumulation might help but haven't tried yet

## 2024-01-25 - "added early stopping - was overfitting badly"
- Training for 10 epochs gave 98% train accuracy but 67% test
- Classic overfit - added patience=3 early stopping
- Much better now, stops around epoch 5-6 usually

## 2024-01-28 - "stratified split wasn't actually stratified"
- Realized train_test_split wasn't preserving class balance
- Fixed with sklearn's stratify parameter
- Also added seed for reproducibility (got tired of different results every run)

## 2024-02-01 - "README written - first draft too formal"
- First version sounded like a research paper, not me
- Rewrote in my own voice, added Karnataka connection
- Still need to add more about my actual struggles

## TODO for later:
- [ ] Try KannadaBERT if it ever gets released on HF
- [ ] Experiment with byte-level BPE for Kannada morphology
- [ ] Collect more sports articles - that class has least data
- [ ] Figure out why MuRIL underperforms on tech articles
- [ ] Add Kannada font support for Windows (currently only works on Linux/Colab)

---

*This is my first "real" NLP project. Made a lot of mistakes but learning tons.*

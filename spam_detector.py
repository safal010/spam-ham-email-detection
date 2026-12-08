import html
import os
import re
import urllib.request
import zipfile
import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

# ==========================================
# STEP 1: Shared Multilingual Text Cleaner
# ==========================================
DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

def clean_multilingual(text):
    # 1. Decode HTML entities and lowercase
    text = html.unescape(str(text)).lower()

    # 2. Normalize Devanagari digits (०-९ -> 0-9) so phone/currency rules work across scripts
    text = text.translate(DEVANAGARI_DIGITS)

    # 3. Replace universal spam signals with placeholder tokens
    text = re.sub(r"(http\S+|www\.\S+)", " urltoken ", text)
    text = re.sub(r"[£$€₹¥]|(?:rs|npr|rmb|रु)\.?(?=\s*\d)", " currencytoken ", text)
    text = re.sub(r"\b\d{5,}\b", " phonetoken ", text)
    text = re.sub(r"\b\d+p\b", " currencytoken ", text)
    text = re.sub(r"\d+", " numtoken ", text)

    # 4. Keep English (a-z), Devanagari (Hindi/Nepali + vowel matras), and Chinese characters
    text = re.sub(r"[^a-z\u0900-\u097f\u4e00-\u9fff\s]", " ", text)

    # 5. Collapse extra whitespace
    return re.sub(r"\s+", " ", text).strip()


# ==========================================
# STEP 2: Load English + Multilingual Data
# ==========================================
if not os.path.exists("data/SMSSpamCollection"):
    url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
    urllib.request.urlretrieve(url, "sms_spam.zip")
    with zipfile.ZipFile("sms_spam.zip", "r") as zip_ref:
        zip_ref.extractall("data")

df_en = pd.read_csv("data/SMSSpamCollection", sep="\t", names=["label", "message"])
df_en["lang"] = "en"

# Curated Hindi, Nepali (Devanagari + Romanized), and Chinese starter dataset
multilingual_samples = [
    # --- HINDI (Spam) ---
    ("spam", "hi", "बधाई हो! आपने ₹50,000 का नकद इनाम जीता है। अभी क्लेम करने के लिए http://prize-in.biz पर क्लिक करें।"),
    ("spam", "hi", "आपका बैंक खाता आज बंद हो जाएगा। तुरंत KYC अपडेट करने के लिए 9876543210 पर कॉल करें।"),
    ("spam", "hi", "मुफ्त रिचार्ज पाएं! अभी इस लिंक www.free-recharge-offer.com पर अपना नंबर दर्ज करें।"),
    ("spam", "hi", "घर बैठे रोज ₹5000 कमाएं बिना किसी निवेश के। व्हाट्सएप करें 8800112233 पर।"),
    ("spam", "hi", "प्रिय ग्राहक, आपका बिजली बिल बकाया है। आज रात कनेक्शन कटने से बचाने के लिए तुरंत भुगतान करें।"),
    ("spam", "hi", "लकी ड्रा विजेता! आपको मुफ्त आईफोन मिला है। डिलीवरी शुल्क ₹199 अभी जमा करें।"),
    ("spam", "hi", "आपका पार्सल डिलीवरी के लिए रुका हुआ है। पता अपडेट करें: http://track-india-post.com"),
    ("spam", "hi", "तुरंत लोन पाएं केवल 5 मिनट में! कम ब्याज दर, बिना दस्तावेज। कॉल करें 9123456789"),
    # --- HINDI (Ham) ---
    ("ham", "hi", "भाई आज शाम 6 बजे चाय पीने चलें क्या?"),
    ("ham", "hi", "कल की मीटिंग के नोट्स मैंने तुम्हारे ईमेल पर भेज दिए हैं।"),
    ("ham", "hi", "माँ ने पूछा है कि तुम घर कब तक आओगे?"),
    ("ham", "hi", "धन्यवाद, मुझे प्रोजेक्ट की फाइल मिल गई है।"),
    ("ham", "hi", "आज ऑफिस से निकलने में थोड़ी देर हो जाएगी, खाना खा लेना।"),
    ("ham", "hi", "क्या तुमने कल का क्रिकेट मैच देखा? बहुत शानदार था।"),
    ("ham", "hi", "कृपया कल सुबह 10 बजे तक अपनी रिपोर्ट जमा कर दें।"),
    ("ham", "hi", "मैं स्टेशन पहुँच गया हूँ, तुम कहाँ हो?"),

    # --- NEPALI: Devanagari & Romanized (Spam) ---
    ("spam", "ne", "बधाई छ! तपाईंले रु १०,००,००० को चिठ्ठा जित्नुभएको छ। पुरस्कार दाबी गर्न 9801234567 मा फोन गर्नुहोस्।"),
    ("spam", "ne", "तपाईंको बैंक खाता निलम्बन गरिएको छ। तुरुन्तै प्रमाणित गर्न http://nepal-bank-verify.com मा जानुहोस्।"),
    ("spam", "ne", "निःशुल्क डाटा प्याक पाउनुहोस्! आजै WIN लेखेर 34567 मा SMS पठाउनुहोस्।"),
    ("spam", "ne", "घरमै बसी दैनिक रु ५००० कमाउनुहोस्। तुरुन्तै सम्पर्क गर्नुहोस् 9841234567"),
    ("spam", "ne", "तपाईंको पार्सल भन्सारमा रोकिएको छ। रु २५० शुल्क तिर्न www.delivery-np.com खोल्नुहोस्।"),
    ("spam", "ne", "Badhai cha! Tapai le Rs 50,000 prize jitnu bhayo. Claim garna http://win-nepal.com ma click garnuhos."),
    ("spam", "ne", "Tapai ko bank account block huna lageko cha. Turuntai KYC update garnu hola 9812345678."),
    ("spam", "ne", "Free recharge ra 10GB data paunu hos! Aile nai yo link kholnus www.free-data-np.biz"),
    # --- NEPALI: Devanagari & Romanized (Ham) ---
    ("ham", "ne", "दाइ आज बेलुका कति बजे भेट्ने हो? कीर्तिपुर चोकमा बसौं है।"),
    ("ham", "ne", "भोलि बिहान कलेज कति बजे सुरु हुन्छ? मलाई नोट्स पठाइदेउ न।"),
    ("ham", "ne", "खाना खायौ? म भर्खर घर आइपुगें।"),
    ("ham", "ne", "हजुरले पठाउनुभएको इमेल प्राप्त भयो, धन्यवाद।"),
    ("ham", "ne", "आज पानी परिरहेको छ, छाता लिएर मात्र बाहिर निस्कनु है।"),
    ("ham", "ne", "Sathi, bholi bihan 7 baje chiya khana bhetam hai."),
    ("ham", "ne", "Maile project ko code GitHub ma push garisake, ekchoti hera ta."),
    ("ham", "ne", "Aaja class huncha ki nai? Malai message gara hai."),

    # --- CHINESE (Spam) ---
    ("spam", "zh", "恭喜您中奖了！您获得了¥50,000现金大奖，请立即点击 http://claim-prize.cn 领取。"),
    ("spam", "zh", "【紧急通知】您的银行账户存在异常，请立即登录 www.bank-security-check.com 验证身份。"),
    ("spam", "zh", "免费领取100元话费券！名额有限，回复TD退订，详情点击 http://promo-gift.cn"),
    ("spam", "zh", "诚聘兼职刷单员，日赚500元，时间自由，加微信 13800138000 立即开始。"),
    ("spam", "zh", "您的快递因地址不详无法派送，请点击 www.express-track-cn.com 支付¥5重新配送费。"),
    ("spam", "zh", "无抵押快速贷款，秒批10万元，低利息，详情请致电 4008889999。"),
    ("spam", "zh", "澳门皇冠赌场上线啦！注册即送¥888体验金，点击 http://casino-vip.biz"),
    ("spam", "zh", "尊敬的用户，您的积分即将清零，请尽快前往 www.points-mall.cn 兑换免费礼品。"),
    # --- CHINESE (Ham) ---
    ("ham", "zh", "你好，我们今天下午六点在咖啡店见面可以吗？"),
    ("ham", "zh", "明天的会议资料我已经发到你的邮箱了，请查收。"),
    ("ham", "zh", "妈妈问你今晚回不回家吃饭？"),
    ("ham", "zh", "谢谢你的帮助，项目代码已经顺利运行了。"),
    ("ham", "zh", "我到地铁站了，大概十分钟后到公司。"),
    ("ham", "zh", "周末有空一起去看电影吗？"),
    ("ham", "zh", "请记得明天上午十点前提交实验报告。"),
    ("ham", "zh", "好的，没问题，我们明天再详细讨论。"),
]

df_multi = pd.DataFrame(multilingual_samples, columns=["label", "lang", "message"])

# Combine and deduplicate
df = pd.concat([df_en, df_multi], ignore_index=True)
df = df.drop_duplicates(subset=["message"]).reset_index(drop=True)
df["label_num"] = df["label"].map({"ham": 0, "spam": 1})
df["clean_message"] = df["message"].apply(clean_multilingual)

print("Dataset loaded successfully!")
print(df.groupby(["lang", "label"]).size().unstack(fill_value=0))


# ==========================================
# STEP 3: Stratified Split & Post-Split Oversampling
# ==========================================
# Stratify by BOTH language and class so every language appears in train & test
strat_key = df["lang"] + "_" + df["label"]

train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=strat_key
)

# Oversample non-English training rows (ONLY in train_df to prevent data leakage!)
non_en_train = train_df[train_df["lang"] != "en"]
train_df_balanced = pd.concat([train_df] + [non_en_train] * 8, ignore_index=True)

X_train = train_df_balanced["clean_message"]
y_train = train_df_balanced["label_num"]
X_test = test_df["clean_message"]
y_test = test_df["label_num"]

print(f"\nTraining samples (after balancing languages): {len(X_train)}")
print(f"Testing samples  (unseen, un-duplicated):     {len(X_test)}")


# ==========================================
# STEP 4: FeatureUnion (Word + Char N-grams) + Calibrated SVM
# ==========================================
multilingual_features = FeatureUnion([
    ("word_tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
    ("char_tfidf", TfidfVectorizer(analyzer="char", ngram_range=(2, 4), sublinear_tf=True))
])

pipeline = Pipeline([
    ("features", multilingual_features),
    ("clf", CalibratedClassifierCV(LinearSVC(random_state=42), cv=5))
])

pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)


# ==========================================
# STEP 5: Evaluate & Save Model
# ==========================================
print("\n=== MULTILINGUAL MODEL EVALUATION (EN + HI + NE + ZH) ===")
print(f"Overall Test F1-Score: {f1_score(y_test, y_pred):.4f}")
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
print(f"Confusion Matrix -> TN: {tn} | FP: {fp} | FN: {fn} | TP: {tp}")
print("\n", classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))

model_filename = "spam_detector_pipeline.joblib"
joblib.dump(pipeline, model_filename)
print(f"Saved multilingual model to '{model_filename}'!")


# ==========================================
# STEP 6: Live Multilingual Sanity Check
# ==========================================
def predict_message(raw_text):
    cleaned = clean_multilingual(raw_text)
    pred = pipeline.predict([cleaned])[0]
    probs = pipeline.predict_proba([cleaned])[0]
    return ("SPAM" if pred == 1 else "HAM"), probs[pred] * 100

live_tests = [
    ("EN", "Hey Safal, are we still meeting at 6pm for coffee?"),
    ("EN", "CONGRATULATIONS! You won a £1,000 gift card. Click http://claim-now.biz!"),
    ("HI", "बधाई हो! आपने ₹25,000 जीते हैं। अभी http://win-cash.in पर क्लिक करें।"),
    ("HI", "कल सुबह 9 बजे ऑफिस में मीटिंग है, समय पर आ जाना।"),
    ("NE", "बधाई छ! तपाईंले रु ५०,००० जित्नुभएको छ। 9801122334 मा फोन गर्नुहोस्।"),
    ("NE", "भाइ भोलि कलेज जाने हो? मलाई बिहान फोन गर है।"),
    ("ZH", "恭喜您获得¥10,000大奖，请点击 www.lucky-draw.cn 立即领取！"),
    ("ZH", "你好，明天的项目报告我已经发到你邮箱了。"),
]

print("\n--- Live Multilingual Predictions ---")
for lang, msg in live_tests:
    label, conf = predict_message(msg)
    print(f"[{lang} | {label:4s} | {conf:5.1f}%] {msg}")
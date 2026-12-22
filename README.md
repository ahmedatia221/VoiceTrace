# VoiceTrace

نسخة نشر لتطبيق تصنيف الصوت من نوتبوك Deepfake Audio Detection على Streamlit Community Cloud.

## ملف النموذج المطلوب

أضف `best_model.pt` بجانب `app.py`. الملف غير مرفق بهذه الحزمة لأنه محفوظ في Google Drive الخاص بالنوتبوك. لا تعِد التدريب إذا كان الملف موجوداً.

يمكن أيضاً إضافة `results.csv` من مجلد التجارب لعرض جدول النتائج.

في Colab، بعد تركيب Drive وتشغيل الخلايا التي تحفظ النموذج، استخدم الخلية التالية للعثور عليه وتنزيله. لو ظهرت عدة نتائج اختر الملف الخاص بالتجربة المطلوبة.

```python
import glob
from google.colab import files

paths = glob.glob('/content/drive/MyDrive/**/best_model.pt', recursive=True)
print(paths)
# بعد التأكد من المسار، ضع المسار الصحيح هنا
files.download(paths[0])
```

يتوقع التطبيق checkpoint يحتوي على `cfg`, `state`, `layer`, `mean`, `std`, `threshold` بنفس تنسيق النوتبوك. استخدم الملف الناتج من خلية F7 إذا كنت تريد نموذجها.

## النشر على Streamlit Community Cloud

1. فك ضغط الحزمة وارفع محتويات مجلد `voicetrace` إلى مستودع GitHub، بما فيها `.streamlit/config.toml` و `best_model.pt`. راجع حق نشر أوزان النموذج قبل جعل المستودع عاماً.
2. افتح https://share.streamlit.io وسجّل الدخول واربط GitHub بالمستودع.
3. اختر Create app ثم المستودع والفرع، واجعل ملف التشغيل `app.py`.
4. اختر Python 3.12 من Advanced settings ثم Deploy.
5. أول تحليل ينزّل XLS-R من Hugging Face، وهو نموذج كبير وقد يتجاوز حدود الذاكرة أو زمن التشغيل في الاستضافة المجانية. إذا حدث ذلك ستحتاج لاستضافة بذاكرة أكبر أو نموذج أخف مدرّب بشكل متوافق.

## التشغيل المحلي

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

على Windows قد تحتاج إلى تثبيت ffmpeg وإضافته إلى PATH لقراءة بعض الصيغ. WAV هو الخيار الأبسط. استخدم Python 3.12.

## ملاحظات

- التحليل على الخادم ويستخدم أول 60 ثانية، مقسمة إلى مقاطع طولها ثانيتان.
- النتيجة درجة معدلة بعتبة التحقق من النوتبوك، وهي تقدير وليست إثباتاً لأصالة الصوت.
- النموذج الأساسي يُنزّل من Hugging Face عند أول استخدام، ويُخزّن في ذاكرة التطبيق أثناء تشغيله.

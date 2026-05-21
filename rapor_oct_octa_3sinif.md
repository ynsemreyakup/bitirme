# OCT ve OCTA 3 Sinifli Siniflandirma Ara Raporu

## 1. Calismanin Kapsami

Bu rapor, `NORMAL`, `DR` ve `AMD` olmak uzere 3 sinifli siniflandirma deneylerinin mevcut durumunu ozetlemek icin hazirlanmistir. Incelenen deneyler iki farkli goruntu modalitesi icermektedir:

- OCTA
- OCT

Degerlendirme, workspace icindeki notebook dosyalarinda kayitli egitim ve test ciktilarina dayanarak yapilmistir.

## 2. Veri Ozeti

Notebook kayitlarina gore CNV sinifi cikarildiktan sonra veri kumesi su hale gelmistir:

- Toplam hasta sayisi: 195
- NORMAL: 160 hasta
- DR: 29 hasta
- AMD: 6 hasta

Hasta bazli split yapisi tum 3 sinifli deneylerde ortaktir:

- Train: 132 hasta
- Validation: 24 hasta
- Test: 39 hasta

Goruntu sayilari:

- Train: 40,128
- Validation: 7,296
- Test: 11,856

Bu dagilim sinif dengesizliginin ciddi oldugunu gostermektedir. Ozellikle AMD sinifi yalnizca 6 hastadan olustugu icin bu sinifa ait yuksek skorlar dikkatli yorumlanmalidir.

## 3. Yontemsel Notlar

Notebook iceriklerine gore modellerde genel olarak su yaklasimlar kullanilmistir:

- ImageNet pretrained backbone
- Hasta bazli split
- Mixup
- Sinif agirliklari
- Focal Loss ve/veya label smoothing
- Bazi deneylerde threshold optimizasyonu
- Bazi OCT deneylerinde TTA

Bu tercihler sinif dengesizligini azaltmak ve az sayidaki DR/AMD orneklerinden daha stabil ogrenme elde etmek icin uygundur.

## 4. Sonuclar

### 4.1 OCTA Sonuclari

| Model | Image Acc | Image Macro-F1 | Image Bal. Acc. | Macro AUC | Patient Acc | Patient Macro-F1 | Patient Bal. Acc. | Not |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| DenseNet121 | 0.9231 | 0.8329 | 0.8890 | - | 0.9744 | 0.9646 | 0.9444 | Hasta bazli en guclu sonuc |
| EfficientNetB0 (threshold) | 0.9250 | 0.8068 | 0.9101 | - | 0.9487 | 0.8482 | 0.9340 | Image-level balanced accuracy en yuksek |
| ResNet18 (threshold) | 0.9100 | 0.7834 | 0.8550 | 0.9143 | 0.9231 | 0.8068 | 0.8785 | Diger iki modele gore daha zayif |

#### OCTA yorumu

- Eger klinik olarak hasta bazli karar daha onemliyse en guclu model `DenseNet121` gorunmektedir.
- Eger image-level balanced accuracy odak noktasi ise `EfficientNetB0` one cikmaktadir.
- `ResNet18`, OCTA tarafinda diger iki mimarinin gerisinde kalmistir.

### 4.2 OCT Sonuclari

| Model | Overall Accuracy | Balanced Accuracy | Macro AUC (OvR) | Ek Not |
|---|---:|---:|---:|---|
| DenseNet121 | 0.9303 | 0.8505 | 0.9361 | Threshold + TTA ile raporlanmis |
| EfficientNetB3 | 0.9320 | 0.8950 | 0.9791 | Mevcut kayitlara gore OCT tarafinin en guclu modeli |
| ResNet18 | 0.9303 | 0.8505 | 0.9361 | DenseNet121 ile ayni nihai skorlar kayitli |

#### OCT yorumu

- Mevcut notebook ciktilarina gore `EfficientNetB3`, OCT modalitesinde en iyi modeldir.
- `EfficientNetB3` hem balanced accuracy hem de macro AUC bakimindan diger OCT deneylerinin onundedir.
- `DenseNet121` ve `ResNet18` notebooklarinda kayitli son metriklerin birebir ayni olmasi, bu iki deneyin tekrar kontrol edilmesini gerektirmektedir.

## 5. Sinif Bazli Gozlemler

Mevcut ciktilarda ortak egilimler sunlardir:

- `NORMAL` sinifi tum modellerde yuksek dogrulukla taninmaktadir.
- `DR` sinifi, genel performansi sinirlayan ana siniftir. Recall degeri bircok deneyde diger siniflara gore daha dusuktur.
- `AMD` sinifinda bazi modeller cok yuksek recall vermektedir; ancak testteki AMD hasta sayisi cok dusuk oldugu icin bu sonuclarin genellenebilirligi sinirlidir.

Ozellikle OCTA hasta-bazli testte AMD icin yalnizca 1 hasta bulunmasi nedeniyle bu sinifa ait hasta-bazli skorlar guclu bir klinik sonuc olarak tek basina sunulmamalidir.

## 6. Genel Degerlendirme

Su anki kayitlara gore savunulabilir genel tablo asagidaki gibidir:

- OCTA icin en dengeli ve en guvenilir model: `DenseNet121`
- OCT icin en guclu model: `EfficientNetB3`
- Tum deneylerde ana zorluk: siddetli sinif dengesizligi ve ozellikle AMD sinifindaki dusuk hasta sayisi

Bu nedenle son sunumda yalnizca overall accuracy vermek yeterli olmayacaktir. En azindan su metriklerin birlikte verilmesi gerekir:

- Accuracy
- Macro-F1
- Balanced Accuracy
- Mumkunse Macro AUC
- Mumkunse hasta-bazli sonuc

## 7. Sinirliliklar ve Dikkat Edilmesi Gereken Noktalar

1. Veri kumesi ciddi derecede dengesizdir.
2. AMD sinifindaki hasta sayisi cok azdir.
3. Bazi notebooklarda eski veya karisik stdout kayitlari bulunmaktadir.
4. `OCT_DenseNet121_3sinif.ipynb` ve `OCT_ResNet18_3sinif.ipynb` dosyalarinda nihai sonuc bloklari ayni gorunmektedir; bu durum raporlanmadan once tekrar calistirma ile dogrulanmalidir.

Bu nedenle kesin yargi su sekilde kurulmalidir:

`Mevcut kayitli deney ciktilarina gore`

ifadesi kullanilmali, kesin ustunluk iddiasi icin notebooklarin temiz sekilde yeniden calistirilmis versiyonlari tercih edilmelidir.

## 8. Hoca Icin Kisa Ozet

Bu asamada 3 sinifli siniflandirmada her iki modalite icin de calisan bir pipeline elde edilmistir. OCTA tarafinda hasta-bazli performans en guclu sonucu DenseNet121 vermistir. OCT tarafinda ise mevcut kayitlara gore en iyi model EfficientNetB3'tur. Bununla birlikte veri setindeki sinif dengesizligi ve AMD sinifinin azligi nedeniyle sonuclar dikkatli yorumlanmalidir. Ayrica OCT tarafinda DenseNet121 ve ResNet18 notebook ciktilarinin yeniden dogrulanmasi teknik olarak gereklidir.

## 9. Sunumda Kullanilabilecek Tek Cumlelik Sonuc

`Mevcut deneylerde OCTA icin en guclu aday DenseNet121, OCT icin ise EfficientNetB3 olarak gorunmektedir; ancak sinif dengesizligi ve bazi notebook ciktilarindaki tutarlilik kontrol ihtiyaci nedeniyle bu sonuclar ara rapor niteligindedir.`

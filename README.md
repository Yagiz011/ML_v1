# Elektrikli Araç Menzil Tahmini

Bir elektrikli aracın azami hızı, batarya kapasitesi, torku ve 0-100 km/s süresinden tek şarjla gidebileceği menzili (km) tahmin eden bir makine öğrenmesi projesi. Dört farklı model eğitildi; tahminler, bilgisayarda çalışan bir web arayüzünden (Türkçe / İngilizce) yapılabiliyor.

![Web arayüzü](docs/screenshot.png)

## Klasör yapısı

```
data/
  original_Data.csv        # ham veri: 478 araç, 22 sütun (ev-database.org)
  data_cleaning.ipynb      # veri temizleme, 5 sütuna indirme
  data.csv                 # modelin kullandığı temiz veri
ML/
  ML.ipynb                 # model eğitimi ve karşılaştırma
  model_*.pkl              # kaydedilmiş 4 model
new_car_pred.ipynb         # terminalden (input ile) yeni araç tahmini
web_app/
  app.py                   # Flask sunucusu
  templates/index.html     # arayüz
  requirements.txt
```

## Veri

Ham veride 478 araç ve marka, model, batarya, şarj, boyutlar gibi 22 sütun var. `data_cleaning.ipynb` içinde menzile doğrudan katkısı olmayan ya da hedefi sızdıran sütunlar atıldı (örneğin `efficiency_wh_per_km`, menzil zaten bundan hesaplandığı için çıkarıldı). Model şu 4 özelliği kullanıyor:

| Özellik | Birim | Aralık |
|---|---|---|
| `top_speed_kmh` | km/s | 125 – 325 |
| `battery_capacity_kWh` | kWh | 21.3 – 118 |
| `torque_nm` | Nm | 113 – 1350 |
| `acceleration_0_100_s` | s | 2.2 – 19.1 |

Hedef: `range_km`. Tekrarlanan satırlar silindikten sonra 449 araç kaldı; %80'i eğitim, %20'si test için ayrıldı.

## Modeller

Test setindeki sonuçlar (`ML/ML.ipynb`):

| Model | Ortalama hata (MAE) | R² |
|---|---|---|
| Linear Regression | 34.6 km | 0.803 |
| Gradient Boosting | 32.8 km | 0.755 |
| Random Forest (350 ağaç) | 29.0 km | 0.790 |
| KNN (k=5, ölçeklenmiş) | 32.8 km | 0.804 |

Random Forest'a göre menzili en çok belirleyen özellik açık ara batarya kapasitesi (%83). Onu 0-100 süresi (%9), azami hız (%4) ve tork (%4) izliyor.

## Web arayüzünü çalıştırma

Gereken paketler:

```
pip install -r web_app/requirements.txt
```

Proje klasöründen başlat:

```
python web_app/app.py
```

Tarayıcıda **http://127.0.0.1:5000** adresini aç. Durdurmak için terminalde `Ctrl+C`. Sistem tamamen bilgisayarında çalışır, internete veri göndermez.

### Neler yapabiliyorsun

- **Hazır araç tipleri:** Şehir arabası, Aile SUV'u, Uzun menzil, Spor araba, Hiper araba. Seçince değerler dolar, kaydırma çubuklarıyla ince ayar yapabilirsin.
- **Canlı araç profili:** Girdiğin değerlere göre aracın sınıfı, çizimi ve göstergeleri anında değişir.
- **Tahmin sonuçları:**
  - dört modelin ortalama menzili, enerji tüketimi, veri setindeki araçlara göre sıralaması ve 1.000 km'de kaç şarj molası gerektiği
  - İstanbul'dan tek şarjla hangi şehre (Bursa, Eskişehir, Ankara, Konya) ulaşılabileceği
  - her modelin ayrı tahmini ve modeller arasındaki fark
  - aracın batarya–menzil grafiğinde gerçek araçlar arasındaki yeri
- **En yakın 3 gerçek araç:** Veri setinde özellikleri en çok benzeyen araçlar; benzerlik yüzdesi, gerçek menzili, özellik karşılaştırması ve ev-database.org linkiyle.
- **TR / EN:** Sağ üstteki düğmeyle dil değişir, seçim tarayıcıda hatırlanır.

### En yakın araç nasıl bulunuyor

Dört özellik veri setinin ortalaması ve standart sapmasıyla ölçeklenir, girilen araca olan uzaklık hesaplanır ve en yakın 3 araç seçilir. Tork değeri eksik olan araçlarda o özellik atlanır. Araç isimleri `data/original_Data.csv` dosyasından okunur. Başka bir dosya kullanmak istersen `.csv`, `.xlsx` ya da `.db` dosyasını `web_app/data/` klasörüne koyman yeterli; `brand` ve `model` (ya da `name`) sütunlarıyla yukarıdaki 4 özelliği ve `range_km`'yi içermeli.

## Terminalden tahmin

Arayüz olmadan denemek için `new_car_pred.ipynb` dosyasını çalıştır; değerleri sırayla sorar ve dört modelin tahminini yazar.

## Notlar

- Modeller scikit-learn 1.9.0 ile kaydedildi. Farklı bir sürümde yüklenirse uyarı verebilir; aynı sürümü kurmak ya da modelleri yeniden eğitip kaydetmek en sağlıklısı.
- Tahminler veri setindeki menzil değerlerine dayanır. Gerçek kullanımda otoyol hızı, soğuk hava ve klima menzili düşürür.

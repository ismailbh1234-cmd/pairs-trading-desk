# Pairs Trading Research Desk — Çoklu-Varlık İstatistiksel Arbitraj & ML Risk Motoru

Piyasa-nötr **çoklu-varlık istatistiksel arbitraj (pairs trading)**, **walk-forward makine öğrenmesi**, **açıklanabilir yapay zeka (XAI)** ve **kuyruk riski yönetimi (CVaR / Risk Parity)** platformu.

Hisse senetleri (BIST, S&P 500, Avrupa), **Forex**, **Emtialar**, **kur-düzeltmeli çapraz piyasalar (Cross-Market)** ve **varlık sınıfları arası (Cross-Asset)** ilişkiler üzerinde **sıfır look-ahead bias (geleceği görme hatası)** prensibiyle çalışır.

---

## Mimari Akış

```mermaid
flowchart LR
    A["Veri Katmanı\n(Pozitif Fiyat & Çift Bazlı Hizalama\nHisse / FX / Emtia + FX→USD)"] --> B["Formation Penceresi\nÇift Yönlü Engle-Granger (Šidák)\nBH-FDR q-Filtresi + ADF + KPSS(c)\nİşlem Serisi Half-Life & Hurst"]
    B --> C["Yavaş Uyarlamalı Kalman\n(Başlangıç-Merkezli Spread Seviyesi\n& Ölçek-Bağımsız Dinamik β)"]
    C --> D["Walk-Forward Markov\n(Hamilton Filter + Çökme Koruması)"]
    C --> E["Makro / Mikro Şok\n(Yönlü Makro + Parkinson OHLC\n+ Geçmiş Bilanço Tarihleri)"]
    D --> F["Walk-Forward ML\n(Şok Modeli + Meta-Labeling\n& XAI Özellik Önemi)"]
    E --> F
    F --> G["Backtest & Risk\n(1+|β| Normalizasyon, 2 Bacak Maliyet\nWhipsaw Stop Kilidi, Rolling CVaR)"]
    G --> H["Ablation Study\nKriz Stres Testi\nInverse-Vol Risk Parity Portföy"]
```

---

## Desteklenen Evrenler

| Evren | İçerik | Makro Faktör | Varsayılan Maliyet | Kur Normalizasyonu |
|---|---|---|---|---|
| `BIST` | Borsa İstanbul (9 hisse) | `USDTRY=X` (iki yönlü) | `15 bps` / bacak | Yerel (TRY) |
| `SP500` | ABD Büyük Ölçekli (10 hisse) | `^VIX` (pozitif sıçrama) | `8 bps` / bacak | Yerel (USD) |
| `EUROPE` | Avrupa (8 hisse) | `^STOXX50E` (negatif şok) | `10 bps` / bacak | Yerel (EUR) |
| `FOREX` | Majör & Çapraz Pariteler (8 parite) | `DX-Y.NYB` (yedek: `UUP`) | `2 bps` / bacak | Doğal |
| `COMMODITIES` | Altın, Gümüş, Platin, Bakır, WTI, Brent, Doğalgaz, Mısır, Buğday | `DX-Y.NYB` (yedek: `UUP`) | `6 bps` / bacak | Doğal |
| `CROSS_MARKET` | `THYAO.IS / LHA.DE`, `TUPRS.IS / TTE.PA`, `GARAN.IS / BBVA` vb. | `^VIX` | `12 bps` / bacak | **USD'ye çevrilir** |
| `CROSS_ASSET` | Emtia ↔ Döviz ↔ Hisse (`BZ=F`, `GC=F`, `USDCAD=X`, `XOM`, `GDX` vb.) | `^VIX` | `8 bps` / bacak | **USD'ye çevrilir** |
| **`CUSTOM`** | Jüri/kullanıcı tarafından girilen herhangi 2 Yahoo Finance sembolü | Seçilebilir | Otomatik | Opsiyonel |

---

## İstatistiksel ve Kantitatif Metodoloji

1. **Formation / Out-of-Sample (OOS) Ayrımı ve Sıralama Disiplini:**
   Çift seçimi **ve sıralaması** yalnızca ilk `formation_ratio` (varsayılan %50) penceresindeki istatistiklerle (`Hurst`, `BH-FDR q`, `Coint p`) yapılır. İzleme listesi ve CLI varsayılan çift seçimi OOS Sharpe'a göre değil Formation sıralamasına göre dizilir; böylece ilk gösterilen çiftte *sunum/seçim yanlılığı (selection bias)* oluşmaz. Tüm performans metrikleri (Getiri, Sharpe, Calmar, MaxDD, CVaR95, İşlem Sayısı) yalnızca görülmemiş OOS döneminde hesaplanır.

2. **Çift Yönlü Engle-Granger (Šidák) + BH-FDR Çoklu Test Tanısı:**
   Eşbütünleşme testi simetrik olmadığı için her çift `(Y, X)` ve `(X, Y)` olarak iki yönde test edilir; seçilen düşük p-değeri iki yönlü **Šidák düzeltmesi** ($p_{\text{adj}} = 1 - (1 - p_{\min})^2$) ile düzeltilerek doğrudan eleme filtresinde kullanılır (`Strict: p_adj < 0.05`, `Relaxed: p_adj < 0.10`, `Exploratory: p_adj < 0.20`). Sonlu örneklemde ($N \approx 250\text{--}380$ gün) 36–45 çift üzerinden hesaplanan **Benjamini-Hochberg FDR (`q`-değeri)** varsayılan olarak **bilgi ve Formation sıralaması amaçlı** raporlanır; istenirse kenar çubuğundaki *Katı BH-FDR q Filtresi* seçeneğiyle doğrudan kesme eşiği olarak da aktif edilebilir. Tek çiftin incelendiği `CUSTOM` modda çoklu tarama yapılmadığı için `FDR q` alanı boş (`—`) bırakılır.

3. **İşlem Serisi Üzerinde Durağanlık, Geri Dönüş Hızı ve Bellek:**
   - **ADF** ($H_0$: birim kök var) + **KPSS (`regression="c"`)** ($H_0$: sabit ortalama etrafında durağanlık var; doğrusal trendli sahte spreadleri reddeder)
   - **Ornstein-Uhlenbeck Half-Life:** $-\ln(2) / \lambda$
   - **Hurst Üssü:** $H < 0.50$ (ortalamaya dönen seri)
   - Tüm bu metrikler yalnızca statik OLS kalıntısında değil, **doğrudan üzerinde işlem yapılan Kalman spread serisinde** (başlangıç ısınma barları sonrasında) ölçülür ve raporlanır.

4. **Kalman Filtresi — Başlangıç-Merkezli Yavaş Uyarlamalı Spread Seviyesi:**
   Durum vektörü, nedensel başlangıç merkezlemesi ($\tilde{y}_t = y_t - y_0$, $\tilde{x}_t = x_t - x_0$) ile varlık fiyat ölçeğinden (`EURUSD ~ 1.1` vs `GC=F ~ 2700`) bağımsız hale getirilir ve düşük durum/gözlem gürültü oranıyla ($\delta = 5 \times 10^{-6}, R = 10^{-2}, P_0 = 10 I_2$) güncellenir:
   $$e_t = (y_t - y_0) - \tilde{H}_t \hat{\tilde{\theta}}_{t|t-1}$$
   Böylece filtre günlük OU sapmalarını sabit terime emerek 1 günlük gürültüye indirgemez; yapısal hedge oranı $\beta_t$'yi yavaşça izlerken gerçek denge spread seviyesinin kalıcılığını (otokorelasyonunu ve yarı ömrünü) korur.

5. **Walk-Forward Markov Rejim Değişimi:**
   İki rejimli (düşük/yüksek varyans) Markov-Switching modeli genişleyen pencerede periyodik olarak yeniden tahmin edilir ve yeni blok yalnızca **ileri Hamilton filtresi** (`.filter()`) ile olasılıklandırılır. Tek-rejimli sakin dönemlerde varyans çökmesine karşı istatistiksel ayrım testi ve nedensel volatilite-oranı *fallback* koruması devrededir.

6. **Parkinson Gün İçi Volatilite (Hacimsiz Piyasalar):**
   Forex ve bazı emtia kontratlarında `Volume = 0` döndüğü için hacim oranı yerine ekonometride standart **Parkinson aralık volatilitesi** kestiricisi kullanılır:
   $$\sigma_{\text{Parkinson}, t} = \frac{\ln(\text{High}_t / \text{Low}_t)}{2\sqrt{\ln 2}}$$

7. **Meta-Labeling & Açıklanabilir Yapay Zeka (XAI):**
   Marcos López de Prado’nun *Meta-Labeling* yaklaşımıyla sinyal kalitesi modeli yalnızca spread’in açıldığı aday günlerde (`|Z| >= 1.25`) eğitilir. Eğitim penceresi `train_end = t - horizon` ile gelecek hedef sızıntısından arındırılır. XAI paneli her iki modelin özellik önem skorlarını ve son gün aktif etkenlerini (`Active_Driver_Score = max(imp) × |Z|`) şeffaf biçimde sunar.

8. **Sermaye Normalizasyonu, Maliyet & Kuyruk Riski (CVaR + Risk Parity):**
   - Brüt maruziyetle normalize edilmiş getiri: $r_{\text{pair}, t} = \frac{r_{y,t} - \beta_{t-1} r_{x,t}}{1 + |\beta_{t-1}|}$
   - İki bacaklı işlem + günlük beta rebalancing maliyeti: $(|\Delta w_y| + |\Delta w_x|) \cdot \text{fee\_bps}/10000$
   - Stop-loss sonrası spread `|Z| <= z_exit` bölgesine dönene kadar yeniden girişi engelleyen *whipsaw kilidi*
   - Rolling **%95 CVaR (Expected Shortfall)** ile pozisyon ölçekleme
   - Çoklu-çift portföyde Eşit Ağırlık (`1/N`) vs nedensel **Inverse-Vol Risk Parity** ($w_{i,t} \propto 1/\sigma_{i,t-1}$)

9. **Veri Sağlamlığı, Asenkron Borsa Saatleri ve Metodolojik Sınırlar:**
   - **Negatif / Sıfır Fiyat Koruması:** Logaritmik dönüşüm öncesinde `<= 0` fiyatlar (örn. Nisan 2020 negatif WTI kontratı) otomatik olarak ayıklanır.
   - **Çift Bazlı Eksik Veri Hizalama:** Evren genelinde `dropna(how="any")` uygulanmaz; kısa geçmişli yeni halka arz semboller diğer çiftlerin tarihsel penceresini kısaltmaz.
   - **Şeffaf Bilanço Takvimi Uyarıları:** Yahoo Finance bilanço takvimi erişim hataları sessizce yutulmaz, kaydedilir ve arayüzde kullanıcıya bildirilir.
   - **Asenkron Kapanış Sağlamlık Kontrolü:** Farklı saat dilimlerinde kapanan çapraz piyasa/varlık çiftlerinde (`BIST`, `Avrupa`, `ABD`) yapay ortalamaya dönüş riskini sınamak için **+1 Gün Gecikmeli Yürütme (`T+2`)** ve **Haftalık (`W-FRI`)** sağlamlık tablosu otomatik üretilir.
   - **Maliyet Modeli Kapsamı:** `fee_bps` çift bacak komisyon/bid-ask spread ve günlük beta dengelemesini kapsar; **açığa satış ödünç alma (short-borrow) faizi, marjin fonlama maliyeti ve sürekli vadeli kontratların (`=F`) vade geçiş (roll yield) farkları** hesaba dahil değildir.

---

## Kurulum, Çalıştırma ve Testler

```bash
# 1. Bağımlılıkları kurun
pip install -r requirements.txt

# 2. Arayüzü başlatın (Apple Borsa OLED Koyu Tema, TR/EN destekli)
streamlit run app.py

# 3. Otomatik doğrulama ve sıfır veri sızıntısı test paketini çalıştırın
python3 -m pytest -v
```

### Dosya Yapısı
- `global_pairs_trading.py` — Çekirdek kantitatif motor (veri, normalizasyon, eşbütünleşme, Kalman, Markov, şok, ML, backtest, ablation, XAI, portföy, kriz stres testi)
- `charts.py` — Etkileşimli Apple Borsa koyu temalı Plotly grafikleri
- `app.py` — 2 sütunlu İzleme Listesi + Detay görünümlü Streamlit arayüzü (`TR / EN` ve `Custom Pair` destekli)
- `tests/test_pipeline.py` — 19 çevrimdışı `pytest` birim ve look-ahead bias testi
- `.github/workflows/tests.yml` — GitHub Actions otomatik test (CI) iş akışı
- `.streamlit/config.toml` — OLED koyu tema yapılandırması
- `Pairs_Trading_Teknik_Kilavuz_ve_Metrik_Sozlugu.pdf` — Sıfırdan başlayanlar ve teknik inceleme için 16 sayfalık kapsamlı Türkçe kılavuz, tüm filtre sayıları ve metrik sözlüğü
- `requirements.txt` — Python bağımlılık listesi
- `LICENSE` — MIT açık kaynak lisansı

### Canlı Yayınlama (Streamlit Community Cloud)
Projeyi GitHub'a yükledikten sonra [share.streamlit.io](https://share.streamlit.io) üzerinden ücretsiz olarak yayına alabilirsiniz:
- **Repository:** `<kullanici-adiniz>/<repo-adiniz>`
- **Branch:** `main`
- **Main file path:** `app.py`

---

## Jüri Soru–Cevap Rehberi

1. **Backtest’te veri sızıntısı (look-ahead bias) olmadığını nasıl kanıtlıyorsunuz?**
   *Çift seçimi yalnızca Formation penceresinde yapılır; Kalman prior innovation, expanding walk-forward Markov `.filter()`, `train_end = t - horizon` ML eğitimi, `.shift(1)` Risk-Parity ağırlıkları ve `.bfill()` yasağı uygulanır. Ayrıca `tests/test_pipeline.py` içinde gelecekteki verileri bozup geçmiş çıktıların birebir aynı kaldığını doğrulayan otomatik testler bulunur.*

2. **Neden ADF ve KPSS testlerini birlikte kullandınız?**
   *ADF'nin sıfır hipotezi birim kök varlığı (durağan dışılık), KPSS'nin (`regression="c"`) sıfır hipotezi ise sabit ortalama etrafında durağanlıktır. İkisini birlikte geçmek hem yanlış pozitif oranını azaltır hem de doğrusal trend içeren sahte spreadleri eler.*

3. **Onlarca çifti aynı anda test ediyorsunuz, p-hacking sorununu nasıl ele aldınız?**
   *Her çiftin iki yönlü Engle-Granger testinden seçilen minimum p-değerine Šidák düzeltmesi ($1 - (1 - p)^2$) uyguluyor, buna ek olarak işlem yapılan spread üzerinde ADF ($p < 0.05$), KPSS(c), Half-Life ve Hurst eşiklerini birlikte şart koşuyoruz. Çift sıralamasını OOS Sharpe yerine yalnızca Formation metrikleriyle yapıyoruz. Evren genelindeki Benjamini-Hochberg `FDR q`-değeri sonlu örneklem gücünü aşırı daraltmamak için varsayılan olarak bilgi/sıralama amaçlı raporlanır; araştırmacı isterse kenar çubuğundan katı `BH-FDR q` kesme filtresini tek tıkla devreye alabilir.*

4. **Forex piyasasında hacim verisi sıfırken mikro-şok filtreniz nasıl çalışıyor?**
   *Hacim verisinin yetersiz olduğu varlıklarda otomatik olarak OHLC tabanlı Parkinson gün içi aralık volatilitesine geçiyoruz; böylece hem merkez bankası/haber sıçramaları hem düz tatil barları yakalanıyor.*

5. **Neden VaR yerine CVaR (Expected Shortfall) kullanıyorsunuz?**
   *VaR yalnızca eşik değerini verir ve kuyruk ötesindeki kaybın büyüklüğünü ölçmez (tutarlı risk ölçüsü değildir). CVaR ise en kötü %5'lik senaryoların ortalama kaybını ölçerek kriz anlarında pozisyon boyutunu daha muhafazakâr küçültür.*

6. **Tek bir çift yerine neden çoklu-çift portföyü kurdunuz?**
   *Tek bir çiftin eşbütünleşme ilişkisi kırıldığında büyük drawdown oluşabilir. Düşük korelasyonlu $N$ çifti Inverse-Vol Risk Parity ile birleştirmek portföy varyansını düşürür, Sharpe ve Calmar oranlarını iyileştirir.*

7. **Çapraz piyasalarda (örn. BIST vs Avrupa/ABD) farklı kapanış saatleri yapay sinyal üretmiyor mu?**
   *Günlük kapanış saatleri arasındaki fark yapay lead-lag etkisi yaratabileceği için çapraz piyasa ve çapraz varlık çiftlerinde otomatik olarak Standart Günlük (`T+1`), +1 Gün Gecikmeli (`T+2`) ve Haftalık (`W-FRI`) yürütme sonuçlarını yan yana karşılaştıran sağlamlık kontrolü sunuyoruz.*

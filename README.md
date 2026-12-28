# Pairs Trading Research Desk — Çoklu-Varlık İstatistiksel Arbitraj & ML Risk Motoru

Piyasa-nötr **çoklu-varlık istatistiksel arbitraj (pairs trading)**, **walk-forward makine öğrenmesi**, **açıklanabilir yapay zeka (XAI)** ve **kuyruk riski yönetimi (CVaR / Risk Parity)** platformu.

Hisse senetleri (BIST, S&P 500, Avrupa), **Forex**, **Emtialar**, **kur-düzeltmeli çapraz piyasalar (Cross-Market)** ve **varlık sınıfları arası (Cross-Asset)** ilişkiler üzerinde **sıfır look-ahead bias (geleceği görme hatası)** prensibiyle çalışır.

---

## Mimari Akış

```mermaid
flowchart LR
    A["Veri Katmanı\n(Hisse / FX / Emtia + FX→USD)"] --> B["Formation Penceresi\nÇift Yönlü Engle-Granger\nADF + KPSS(c) + BH-FDR\nHalf-Life & Hurst"]
    B --> C["Kalman Filtresi\n(Prior Innovation & Dinamik β)"]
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

1. **Formation / Out-of-Sample (OOS) Ayrımı:**
   Çift seçimi yalnızca ilk `formation_ratio` (varsayılan %50) penceresinde yapılır. Tüm performans metrikleri (Getiri, Sharpe, Calmar, MaxDD, CVaR95, İşlem Sayısı) yalnızca görülmemiş OOS döneminde hesaplanır.

2. **Çift Yönlü Engle-Granger + Çoklu Test Düzeltmesi (BH-FDR):**
   Eşbütünleşme testi simetrik olmadığı için her çift `(Y, X)` ve `(X, Y)` olarak iki yönde test edilir ve düşük p-değerli yön seçilir. Aynı evrendeki onlarca testten doğan Tip-I hata (*p-hacking*) riski için **Benjamini-Hochberg FDR (`q`-değeri)** raporlanır.

3. **Durağanlık, Geri Dönüş Hızı ve Bellek:**
   - **ADF** ($H_0$: birim kök var) + **KPSS (`regression="c"`)** ($H_0$: sabit ortalama etrafında durağanlık var; doğrusal trendli sahte spreadleri reddeder)
   - **Ornstein-Uhlenbeck Half-Life:** $-\ln(2) / \lambda$
   - **Hurst Üssü:** $H < 0.50$ (ortalamaya dönen seri)

4. **Kalman Filtresi — Prior Innovation:**
   Spread, durum vektörü $\theta_t = [\alpha_t, \beta_t]^T$ güncellenmeden **önceki** bir adım ileri tahmin hatası (*prior innovation*) olarak kaydedilir:
   $$e_t = y_t - H_t \hat{\theta}_{t|t-1}$$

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

3. **Onlarca çifti aynı anda test ediyorsunuz, p-hacking sorununu nasıl çözdünüz?**
   *Tüm aday çiftlere Benjamini-Hochberg FDR düzeltmesi uygulayıp ham `p`-değerinin yanında `FDR q`-değerini raporluyoruz.*

4. **Forex piyasasında hacim verisi sıfırken mikro-şok filtreniz nasıl çalışıyor?**
   *Hacim verisinin yetersiz olduğu varlıklarda otomatik olarak OHLC tabanlı Parkinson gün içi aralık volatilitesine geçiyoruz; böylece hem merkez bankası/haber sıçramaları hem düz tatil barları yakalanıyor.*

5. **Neden VaR yerine CVaR (Expected Shortfall) kullanıyorsunuz?**
   *VaR yalnızca eşik değerini verir ve kuyruk ötesindeki kaybın büyüklüğünü ölçmez (tutarlı risk ölçüsü değildir). CVaR ise en kötü %5'lik senaryoların ortalama kaybını ölçerek kriz anlarında pozisyon boyutunu daha muhafazakâr küçültür.*

6. **Tek bir çift yerine neden çoklu-çift portföyü kurdunuz?**
   *Tek bir çiftin eşbütünleşme ilişkisi kırıldığında büyük drawdown oluşabilir. Düşük korelasyonlu $N$ çifti Inverse-Vol Risk Parity ile birleştirmek portföy varyansını düşürür, Sharpe ve Calmar oranlarını iyileştirir.*

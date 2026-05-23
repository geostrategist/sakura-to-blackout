# 從櫻花早開到夏季缺電

> 氣候變遷通識教學設計 · 五個跨域模組 · 從浪漫入口到在地著陸

一門以資料素養為核心的氣候變遷通識課程，以 UNESCO 認知—情意—行為框架（Mochizuki & Bryan, 2015）結合 Calzada Prado & Marzal (2013) 的資料識讀五域，在 18 週內帶領非理工科學生親手把氣候變遷畫出來。

## 五個模組

| # | 主題 | 統計結構 | 資料源 |
|---|---|---|---|
| 1 | 京都櫻花｜剪刀效應 | 漸進趨勢 · OLS | OWID + GitHub 鏡像（Aono & Kazui 2008）+ NASA GISTEMP |
| 2 | 勃艮第葡萄｜歷史斷層 | 斷點 · t 檢定 + CUSUM | NOAA 古氣候（Chuine 2004） |
| 3 | 台灣登革熱｜非線性失靈 | 倒 U · GAM vs OLS | 疾管署登革熱開放資料 + NASA POWER（台南，本土） |
| 4 | 北極海冰｜死亡螺旋 | 螺旋退縮 · 極坐標 | NSIDC Sea Ice Index v4.0 |
| 5 | 台灣電力｜在地剪刀 | 雙軸時序 | 台電 / data.gov.tw（每日更新） |

## 真實計算數據

每一頁的「真實資料」區段都是從原始來源**即時下載並計算**的結果，不是預先寫死的數字：

- **京都櫻花**：β = −9.53 天/°C、R² = 0.323（132 個 1880 後重疊年份）
- **勃艮第葡萄**：CUSUM 自動斷點 = 1989（與先驗 1988 僅差 1 年）、Cohen's d = 0.80
- **台灣登革熱**：台南本土 192 個月，線性 Pearson r = 0.135、OLS R² = 0.018（近乎為零），但 GAM 揭露峰值約 27.4°C 的倒 U（分箱月均 2 → 670 → 314）
- **北極海冰**：1979 → 2025 下降 32.6%、線性外推無冰年 = 2066
- **台灣電力**：尖峰負載成長 +489%（6,918 → 40,752 MW）

## 配套程式碼

- `assets/code/module1_kyoto_sakura.py`
- `assets/code/module2_breakpoint.py`
- `assets/code/module3_dengue_gam.py`
- `assets/code/module4_death_spiral.py`
- `assets/code/module5_taiwan_power.py`
- `assets/code/appendix_full_code.py`（論文附錄二整合版；含模組一、二、四、五）

## 授權

- **教學設計**：國立實踐大學會計暨稅務學系
- **教材授權**：CC BY 4.0（程式碼與教學指引）
- **資料授權**：各資料源獨立授權

## 在本機開啟

```bash
python -m http.server 8000
```
然後開 http://localhost:8000/

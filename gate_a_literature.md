# Gate A: literature gap matrix และการตรวจ DOI (11 ธ.ค. 2026)

## ผลตัดสิน Gate A

ไม่พบงานที่เทียบเท่ากันทางคณิตศาสตร์กับ N1–N2 จึงไม่ต้องหยุด แต่ต้องแคบข้ออ้างความใหม่ลง เพราะ "ใช้ reference null + อัลกอริทึมเดิม + Monte Carlo p-value เพื่อทดสอบ K = 1" มีมาแล้วใน Clest (2002) และ M3C (2020) สิ่งที่ใหม่คือการทำแบบนี้กับสถิติความสอดคล้องของเพื่อนบ้านที่ปรับ chance แบบแม่นตรง พร้อมทฤษฎีบททิศทาง bias

## Gap matrix

| งาน | สถิติ | ปรับ chance | Reference null + อัลกอริทึมเดิม | ทดสอบ K = 1 | กลุ่มรูปทรงโค้ง | ทฤษฎี bias split/merge |
| --- | --- | --- | --- | --- | --- | --- |
| Schilling (1986), Henze (1988) | สัดส่วนเพื่อนบ้านป้ายเดียวกัน (สองตัวอย่าง) | มี (E₀ ภายใต้ permutation) | ไม่ (ไม่ใช่ clustering) | ไม่เกี่ยว | ไม่เกี่ยว | ไม่ |
| Tibshirani et al. (2001) Gap | log W_K (dispersion) | ไม่ | มี (uniform box) | มี | ไม่ (dispersion) | ไม่ |
| Dudoit & Fridlyand (2002) Clest | prediction accuracy | ไม่ | มี (uniform) | มี | ขึ้นกับอัลกอริทึม | ไม่ |
| John et al. (2020) M3C | consensus stability (PAC) | ไม่ | มี (Gaussian ตาม PCA) | มี (MC p-value + beta fit) | ขึ้นกับอัลกอริทึม | ไม่ |
| Akhanli & Hennig (2020) | หลายดัชนีรวมกัน | ปรับเทียบด้วย partition สุ่มบนข้อมูลเดิม | ไม่ (partition สุ่ม ไม่ใช่ข้อมูลสุ่ม) | ไม่ | บางส่วน | ไม่ |
| Liu et al. (2013) CVNN | separation จาก kNN + compactness | ไม่ | ไม่ | ไม่ | บางส่วน | ไม่ |
| Gagolewski et al. (2021) WCNN, DuNN | สัดส่วน kNN ในกลุ่ม, OWA-Dunn บน kNN | ไม่ | ไม่ | ไม่ | ดี | ไม่ |
| Moulavi et al. (2014) DBCV | density sparseness/separation | ไม่ | ไม่ | ไม่ | ดี | ไม่ |
| Adolfsson et al. (2019) clusterability | dip, Silverman, Hopkins | ไม่เกี่ยว | บางวิธี | มี (ก่อน clustering) | dip-dist เท่านั้น | ไม่ |
| Modak (arXiv 2605.20806, 2026) | p-value จาก chi-square ของระยะรายจุด | ไม่ | ไม่ | มี | ไม่ระบุ | ไม่ |
| **NC-MSITCVI (งานนี้)** | κ = chance-corrected kNN agreement | **แม่นตรง (E₀, Var₀)** | **มี** | **มี (exchangeable pool)** | ดี (synthetic) | **มี (ทฤษฎีบท 4, 5)** |

Benchmark ล่าสุดที่ต้องอ้างเพิ่ม: Simpson, Campello & Stojanovski (2026) ทดสอบ 26 ดัชนีบน 16,177 ชุดข้อมูล และไม่มีดัชนีที่ปรับเทียบด้วย reference data หรือทดสอบ K = 1

## ข้ออ้างความใหม่ฉบับแคบลง

- N1 (เดิม: reference calibration) → "reference-data calibration ของสถิติ kNN agreement ที่ปรับ chance แบบแม่นตรง" ต้องอ้าง Gap, Clest, M3C เป็นแนวคิดต้นทาง
- N2 (เดิม: ทดสอบ K = 1) → "การทดสอบ K = 1 ที่ใช้สถิติเดียวกับที่ใช้เลือก partition โดยใช้ exchangeable pool" ไม่ใช่ครั้งแรกที่มีการทดสอบ K = 1
- N3 คงเดิมแต่วางเป็นผลเสริม (ขยาย Schilling/Henze)
- N4 เป็นจุดขายหลักทางทฤษฎี: ทฤษฎีบท 4 (merge bias แม่นตรง) และทฤษฎีบท 5 (split bias จาก dimension mismatch)

## การตรวจเอกสารอ้างอิง

| รายการ | สถานะ | ข้อมูลที่ตรวจได้ |
| --- | --- | --- |
| Akhanli & Hennig (2020) | ยืนยัน | Statistics and Computing 30, 1523–1544; DOI 10.1007/s11222-020-09958-2 |
| Gagolewski, Bartoszuk & Cena | ต้องแก้ปี | ตีพิมพ์ใน Information Sciences 2021 (ไม่ใช่ 2022); arXiv 2208.01261 ยืนยัน; DOI ฉบับวารสารเปิดตรวจไม่ได้ (ต้องตรวจด้วยเบราว์เซอร์) |
| Henze (1988) | ยืนยัน | Annals of Statistics 16(2); project euclid id aos/1176350835 (DOI 10.1214/aos/1176350835) |
| Liu et al. (2013) | ยืนยันชื่อเรื่อง/วารสาร | IEEE Trans. Cybernetics 2013 (dblp journals/tcyb/LiuLXGWW13); DOI ต้องตรวจด้วยเบราว์เซอร์ |
| Moulavi et al. (2014) DBCV | ยืนยัน | SIAM SDM 2014 |
| Romano et al. (2016) | ยืนยัน | JMLR 17 (paper 15-627) |
| Schilling (1986) | ยืนยันชื่อเรื่อง | JASA 81(395); DOI ต้องตรวจด้วยเบราว์เซอร์ |
| Schlake & Beecks (2025) | ยืนยัน | Proc. DATA 2025, 363–373; DOI 10.5220/0013495500003967 |
| Tibshirani et al. (2001) | ยืนยัน | JRSS-B 63(2), 411–423 |
| Vinh et al. (2010) | ยืนยัน | JMLR 11, 2837–2854 |
| Yan, Yin & Liu (2025) | ยืนยัน | Axioms 14(8), 578; DOI 10.3390/axioms14080578 |
| Yan & Zhao (2026) | ยืนยัน | Axioms 15(5), 366; DOI 10.3390/axioms15050366 |
| Davies & Bouldin (1979), Rousseeuw (1987), Newman (2006), Phipson & Smyth (2010) | งานคลาสสิก ไม่ได้เปิดตรวจรอบนี้ | Crossref ถูกบล็อกจากเครื่องที่ใช้ |
| DOI 10.3390/math13061017 (จาก v1) | ระบุได้ | Wang, Zhang & Yue (2025) "A Validity Index for Clustering Evaluation by Grid Structures", Mathematics 13(6), 1017 — ใช้อ้างเป็นงาน CVI ล่าสุดในวารสารเป้าหมายได้ |
| DOI 10.1002/sam.70061 (จาก v1) | ระบุได้ | Simpson, Campello & Stojanovski (2026) "Benchmarking of Clustering Validity Measures Revisited", Statistical Analysis and Data Mining (arXiv 2511.05983) — ควรอ้าง |
| DOI 10.1016/j.ins.2024.121510 (จาก v1) | น่าจะเป็น แต่ยังไม่ยืนยัน | ผลค้นหาชี้ไปที่ "Assessing clustering methods using Shannon's entropy" (Information Sciences 689, 2025) เปิดหน้า ScienceDirect ไม่ได้ |

งานใหม่ที่ควรเพิ่มในเอกสารอ้างอิง: Dudoit & Fridlyand (2002) Genome Biology 3(7) research0036; John et al. (2020) Scientific Reports 10, 1816, DOI 10.1038/s41598-020-58766-1; Adolfsson, Ackerman & Brownstein (2019) Pattern Recognition (arXiv 1808.08317); Simpson et al. (2026)

## แหล่งที่เปิดตรวจ
- https://link.springer.com/content/pdf/10.1007/s11222-020-09958-2.pdf
- https://pmc.ncbi.nlm.nih.gov/articles/PMC7000518
- https://arxiv.org/pdf/1808.08317.pdf
- https://arxiv.org/pdf/2511.05983
- https://onlinelibrary.wiley.com/doi/10.1002/sam.70061 (ผลค้นหา)
- https://arxiv.org/html/2605.20806
- https://www.mdpi.com/2227-7390/13/6/1017
- https://www.mdpi.com/2075-1680/14/8/578
- https://www.mdpi.com/2075-1680/15/5/366
- https://www.scitepress.org/PublishedPapers/2025/134955
- https://pdf.arxiv.org/pdf/2208.01261
- https://www.jmlr.org/papers/v17/15-627.html
- https://ideas.repec.org/a/bla/jorssb/v63y2001i2p411-423.html

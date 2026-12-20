# Klasifikasi Hasil Akhir Akademik Menggunakan R-GCN pada OULAD

Proyek Akhir Mata Kuliah **Graf Sains Data**, Program Studi S1 Sains Data, FMIPA, Universitas Negeri Surabaya, Kelas **2024-B**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kikin312005/UAS-GSD/blob/main/Graph_Final_Project.ipynb)
![Dataset](https://img.shields.io/badge/Dataset-OULAD-blue)
![Framework](https://img.shields.io/badge/Framework-PyTorch%20Geometric-orange)
![Model](https://img.shields.io/badge/Model-Custom%20R--GCN-green)

## Tim Penyusun Kelompok 6

* **Rafael Hartono** `24031554166`
* **Sholikin** `24031554098`
* **Dian Rohmatul Islam** `24031554047`
* **Afifah** `24031554202`

---

## 1. Ringkasan Proyek

Proyek ini menyelesaikan tugas **Node Classification** pada **Open University Learning Analytics Dataset** atau OULAD menggunakan **Relational Graph Convolutional Network** atau R-GCN kustom berbasis PyTorch Geometric. Berbeda dari pendekatan tabular konvensional yang memperlakukan baris mahasiswa secara terisolasi, dataset dimodelkan sebagai **graf heterogen** sehingga informasi atribut node, atribut edge, dan struktur relasi antarentitas dapat dipelajari secara simultan untuk memprediksi `final_result` pada node `Enrollment` ke dalam empat kelas, yaitu **`Pass`**, **`Fail`**, **`Withdrawn`**, dan **`Distinction`**.

* **Pertanyaan Analisis:** Bagaimana penerapan R-GCN pada graf heterogen dapat mengklasifikasikan hasil akhir akademik mahasiswa ke dalam empat kategori, yaitu `Distinction`, `Pass`, `Fail`, dan `Withdrawn`?
* **Dataset Sumber:** [UCI Machine Learning Repository, Open University Learning Analytics Dataset](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset) yang terdiri atas 7 file CSV.

---

## 2. Alur Kerja Proyek

![Diagram Alur Proses Pengolahan Data dan Pelatihan Model R-GCN](visualisasi/gambar_01_flowchart.png)
*Gambar 1. Diagram alur pengolahan data, pembentukan graf heterogen, pelatihan R-GCN, dan evaluasi.*

1. **Pengumpulan dan Pembersihan Data:** Mengolah 7 tabel CSV, yaitu `studentInfo`, `studentRegistration`, `courses`, `assessments`, `studentAssessment`, `vle`, dan `studentVle`. Menangani tanda `?` dan nilai kosong dengan imputasi beserta kolom indikator. Nilai `imd_band` diubah menjadi `"Unknown"`, `date_registration` diisi median per modul dan presentasi, `date` assessment diisi `module_presentation_length`, `week_from` dan `week_to` diisi `-1` dengan indikator ketersediaan, serta `score` kosong ditandai dengan `is_unscored`.
2. **Pembentukan Graf Heterogen:** Membangun 5 jenis node dengan total `67.970` node memakai awalan ID unik `STU_`, `ENR_`, `CRS_`, `ASM_`, dan `VLE_`. Matriks fitur node berukuran `67.970 x 81` dibentuk dengan One-Hot Encoding dan `StandardScaler`. Graf awal memiliki 6 relasi dengan `2.206.164` edge, lalu ditambah 3 *reverse relation* sehingga total menjadi **9 tipe relasi dengan `4.373.165` edge** untuk aliran pesan dua arah.
3. **Pembagian Data dan Penanganan Imbalance:** *Stratified split* rasio **70:15:15** dengan `random_state=42` menghasilkan **22.815 data latih**, **4.889 data validasi**, dan **4.889 data uji**. *StandardScaler* hanya di-fit pada data latih untuk mencegah *data leakage*. Ketidakseimbangan kelas ditangani dengan bobot kelas bertipe *balanced*, yaitu `Pass` sebesar `0,6592`, `Fail` sebesar `1,1555`, `Withdrawn` sebesar `0,8023`, dan `Distinction` sebesar `2,6943`.
4. **Mini-Batch Graph Sampling:** Menggunakan `NeighborLoader` dengan ukuran batch `32` dan pengambilan tetangga `[15, 10]` untuk hop pertama dan kedua. Proses ini menghasilkan `713` batch latih, `153` batch validasi, dan `153` batch uji.
5. **Arsitektur Custom R-GCN:** Terdiri atas sekitar `94.084` parameter dengan 2 layer konvolusi relasional `81 → 64 → 64` yang memiliki bobot khusus per relasi, *edge linear* untuk fitur edge 5 dimensi, *root linear* sebagai *self-loop*, Batch Normalization, ReLU, Dropout `0,3`, dan layer klasifikasi linear `64 → 4`.
6. **Pelatihan dan Early Stopping:** Menggunakan optimizer `AdamW` dengan `lr=0.001` dan `weight_decay=1e-4`, scheduler `ReduceLROnPlateau`, weighted Cross-Entropy Loss, batas maksimal `200` epoch, serta *early stopping* dengan `patience=10` berdasarkan validation loss.

---

## 3. Struktur Graf Heterogen dan Exploratory Network Analysis

### Spesifikasi Node dan Relasi

| Jenis Node | Jumlah | Persentase | Jenis Relasi | Arah Relasi | Jumlah Edge |
| :--- | ---: | ---: | :--- | :--- | ---: |
| `Enrollment` target | 32.593 | 47,95% | `HAS_ENROLLMENT` | Student ke Enrollment | 32.593 |
| `Student` | 28.785 | 42,35% | `BELONGS_TO` dan REV | Enrollment ke Course bolak-balik | 32.593 |
| `LearningMaterial` | 6.364 | 9,36% | `HAS_ASSESSMENT` | Course ke Assessment | 206 |
| `Assessment` | 206 | 0,30% | `TAKES_ASSESSMENT` dan REV | Enrollment ke Assessment bolak-balik | 173.912 |
| `Course` | 22 | 0,03% | `PROVIDES` | Course ke LearningMaterial | 6.364 |
| **Total Node** | **67.970** | **100%** | `ACCESSES` dan REV | Enrollment ke LearningMaterial bolak-balik | 1.960.496 |

![Visualisasi Setelah Preprocessing Pembentukan Reverse Edge](visualisasi/gambar_02_reverse_edge.png)
*Gambar 2. Skema graf heterogen setelah preprocessing dan penambahan 3 reverse relation yaitu `REV_BELONGS_TO`, `REV_TAKES_ASSESSMENT`, dan `REV_ACCESSES`.*

![Visualisasi Keseluruhan Graf](visualisasi/gambar_03_full_graph.png)
*Gambar 3. Visualisasi keseluruhan graf OULAD yang memperlihatkan dominasi node `Enrollment`, `Student`, dan `LearningMaterial`.*

![Visualisasi Struktur Heterograf](visualisasi/gambar_04_heterograph_structure.png)
*Gambar 4. Struktur relasi berarah antar lima jenis node pada heterograf OULAD.*

![Student Ego-Graph STU_622899](visualisasi/gambar_05_ego_graph.png)
*Gambar 5. Contoh Student Ego-Graph `STU_622899` pada 2 dari 22 Course dengan 131 node dan 128 edge yang menunjukkan peran node `Enrollment` sebagai jembatan antara mahasiswa, mata kuliah, penilaian, dan materi VLE.*

### Temuan Utama ENA dan Interpretasi Struktural

* **Sparsity Sangat Tinggi:** Dari `4.619.852.930` kemungkinan edge berarah, hanya `2.206.164` yang terbentuk dengan **density `0,047754%`** dan **sparsity `99,952246%`**. Relasi paling padat terdapat pada `BELONGS_TO`, `HAS_ASSESSMENT`, dan `PROVIDES` sebesar `4,545455%`, sedangkan terendah pada `HAS_ENROLLMENT` sebesar `0,003474%`. Kondisi ini wajar karena interaksi akademik bersifat selektif per mata kuliah dan periode.
* **Distribusi Degree Timpang:** Rata-rata total degree adalah `64,92`, tetapi **median hanya `7`** dengan nilai maksimum **`2.830`**. Node `Course` dengan rata-rata `1.780,14` dan `Assessment` dengan rata-rata `845,23` berperan sebagai *hub* informasi utama, diikuti `LearningMaterial` sebesar `309,06`, `Enrollment` sebesar `67,49`, dan `Student` sebesar `1,13`.
* **Konektivitas Utuh:** Terdapat **1 Weakly Connected Component** yang mencakup **100% node atau `67.970` node**, `67.970` SCC berukuran 1 tanpa siklus berarah antar-node pada graf awal, dan **0 isolated node**.
* **Cakupan Relasi Tidak Penuh:** Relasi `TAKES_ASSESSMENT` memiliki *source coverage* `79,29%` karena `6.750` Enrollment belum memiliki relasi penilaian langsung, sedangkan `ACCESSES` sebesar `89,68%` karena `3.365` Enrollment tidak memiliki akses VLE langsung. Hal ini menegaskan pentingnya proses *message passing* melalui relasi lain dan *reverse edge*.

---

## 4. Exploratory Data Analysis dan Kualitas Data

![Distribusi Kelas Target](visualisasi/gambar_06_class_distribution.png)
*Gambar 6. Distribusi empat kelas target `final_result` pada 32.593 data Enrollment.*

* **Ketidakseimbangan Kelas Sekitar 4 Banding 1:** Kelas `Pass` berjumlah `12.361` atau `37,93%`, `Withdrawn` sebanyak `10.156` atau `31,16%`, `Fail` sebanyak `7.052` atau `21,64%`, dan `Distinction` sebanyak `3.024` atau `9,28%`. Tanpa pembobotan kelas, model akan cenderung bias ke kelas mayoritas.
* **Missing Values:** Persentase tertinggi terdapat pada `week_from` dan `week_to` sebesar `82,39%`, disusul `date_unregistration` sebesar `69,10%` yang mayoritas menandakan mahasiswa **tidak** mengundurkan diri, `imd_band` sebesar `3,41%`, serta `score` sebesar `0,10%`.
* **Outlier Tetap Dipertahankan:** Terdapat outlier pada `num_of_prev_attempts` sebanyak `4.172` atau `12,80%`, `sum_click` sebanyak `1.314.646` atau `12,34%`, `weight` sebanyak `24` atau `11,65%`, dan `studied_credits` sebanyak `350` atau `1,07%`. Seluruhnya dipertahankan karena mencerminkan variasi perilaku belajar aktual.
* **Duplikasi `studentVle`:** Ditemukan `787.170` baris duplikat atau `7,39%` dari total `10.655.280` baris, sehingga data diagregasi berdasarkan `code_module`, `code_presentation`, `id_student`, dan `id_site` dengan menjumlahkan `sum_click`.

---

## 5. Hasil Eksperimen dan Interpretasi Mendalam

Dua skenario dibandingkan pada **4.889 data uji** yang identik. Pertama adalah skenario **With Score** yang menyertakan fitur `score` pada relasi `TAKES_ASSESSMENT`. Kedua adalah skenario **Without Score** yang menghilangkan fitur `score` untuk menguji prediksi murni dari profil mahasiswa, struktur graf, dan aktivitas VLE.

### Kurva Pembelajaran

![Grafik Training dan Validation Loss serta Accuracy With Score](visualisasi/gambar_07_curve_with_score.png)
*Gambar 7. Kurva Training dan Validation Loss serta Accuracy untuk eksperimen **With Score** yang berhenti pada epoch 37 dengan best epoch 27.*

![Grafik Training dan Validation Loss serta Accuracy Without Score](visualisasi/gambar_08_curve_without_score.png)
*Gambar 8. Kurva Training dan Validation Loss serta Accuracy untuk eksperimen **Without Score** yang berhenti pada epoch 30 dengan best epoch 20.*

### Perbandingan Metrik Utama

| Metrik | With Score | Without Score | Selisih |
| :--- | ---: | ---: | ---: |
| Total Epoch | 37 | 30 | +7 epoch |
| Best Epoch | **27** | **20** | +7 epoch |
| Best Validation Loss | **0,8499** | 0,9396 | **-0,0897** |
| Train Accuracy | 57,36% | 54,32% | +3,04% |
| Validation Accuracy | 58,64% | 53,65% | +4,99% |
| **Test Accuracy** | **55,80%** | **52,28%** | **+3,52%** |
| **Macro Precision** | **55,74%** | **52,52%** | **+3,22%** |
| **Macro Recall** | **59,49%** | **53,89%** | **+5,60%** |
| **Macro F1-Score** | **54,08%** | **50,14%** | **+3,94%** |
| Weighted F1-Score | **57,50%** | 54,67% | +2,83% |

### Performa per Kelas pada Data Uji

| Kelas dan Support | With Score Precision | With Score Recall | With Score F1 | Without Score Precision | Without Score Recall | Without Score F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pass** `1.854` | 0,7198 | 0,4725 | **0,5705** | 0,6472 | 0,4612 | 0,5386 |
| **Fail** `1.058` | 0,4481 | 0,5425 | **0,4908** | 0,4561 | 0,4811 | 0,4683 |
| **Withdrawn** `1.524` | 0,7741 | 0,6161 | **0,6862** | 0,7805 | 0,5997 | 0,6783 |
| **Distinction** `453` | 0,2878 | 0,7483 | **0,4157** | 0,2170 | 0,6137 | 0,3206 |

### Visualisasi Embedding dan Confusion Matrix

![PCA Visualization of R-GCN Embeddings](visualisasi/gambar_09_pca_embeddings.png)
*Gambar 9. Proyeksi PCA embedding R-GCN pada data uji antara skenario **With Score** di kiri dengan PC1 42,38% dan PC2 16,68% melawan **Without Score** di kanan dengan PC1 46,72% dan PC2 13,45%.*

![Confusion Matrix R-GCN With Score](visualisasi/gambar_10_confusion_matrix_with_score.png)
*Gambar 10. Confusion Matrix eksperimen **With Score** pada 4.889 data uji.*

**Confusion Matrix Without Score pada 4.889 data uji:**

| Actual dan Predicted | Pass | Fail | Withdrawn | Distinction |
| :--- | ---: | ---: | ---: | ---: |
| **Pass** `1.854` | **855** | 158 | 49 | 792 |
| **Fail** `1.058` | 218 | **509** | 203 | 128 |
| **Withdrawn** `1.524` | 103 | 424 | **914** | 83 |
| **Distinction** `453` | 145 | 25 | 5 | **278** |

---

### Interpretasi Hasil Secara Kritis

1. **Fitur `score` Memberi Sinyal Kuat Namun Bukan Satu-Satunya Penentu:** Penambahan atribut `score` pada relasi `TAKES_ASSESSMENT` meningkatkan *Test Accuracy* sebesar **+3,52 poin persentase** dari `52,28%` menjadi `55,80%`, mendongkrak *Macro F1* sebesar **+3,94 poin persentase** dari `50,14%` menjadi `54,08%`, serta menurunkan *Best Validation Loss* dari `0,9396` menjadi `0,8499`. Fakta bahwa model *Without Score* tetap mencapai akurasi `52,28%` jauh di atas tebakan acak `25%` membuktikan bahwa **pola interaksi VLE dan struktur graf** sendiri sudah memuat sinyal akademik yang bermakna.
2. **Trade-Off Bobot Kelas Terlihat Jelas pada `Distinction`:** Bobot kelas `Distinction` sebesar `2,6943` atau sekitar 4 kali bobot `Pass` berhasil mendongkrak **Recall `Distinction` hingga `0,7483`**, tetapi memicu banyak *false positive* dari kelas `Pass`. Tercatat **694 data `Pass` salah diprediksi sebagai `Distinction`** pada *With Score*, lalu memburuk menjadi **792 data** pada *Without Score*. Akibatnya Precision `Distinction` rendah, yaitu `0,2878` dan `0,2170`.
3. **`Withdrawn` Paling Mudah Dikenali:** Pada kedua eksperimen, `Withdrawn` selalu mencetak F1-Score tertinggi sebesar `0,6862` dan `0,6783` dengan Precision tinggi sebesar `0,7741` dan `0,7805`. Pola berhenti mengakses VLE dan tidak mengumpulkan tugas sangat kontras dibanding mahasiswa aktif. Meski demikian masih terdapat kebingungan signifikan dengan kelas `Fail`, yaitu **449** pada *With Score* dan **424** pada *Without Score* karena keduanya sama-sama menunjukkan keterlibatan rendah.
4. **Tidak Terindikasi Overfitting Berat:** Pada *With Score*, selisih hasil latih, validasi, dan uji sangat tipis dengan Train Accuracy `57,36%`, Validation Accuracy `58,64%`, Test Accuracy `55,80%`, dan Best Validation Loss `0,8499`. Pada *Without Score*, Train Loss `0,9605`, Validation Loss `0,9495`, dan Test Loss `0,9542` juga berdekatan. Artinya, performa yang belum optimal bukan disebabkan oleh *overfitting*, melainkan karena **kapasitas pemisahan fitur antarkelas terutama `Pass` melawan `Distinction` serta `Withdrawn` melawan `Fail` masih saling bertindih**, sebagaimana terlihat pada plot PCA pada Gambar 9.

---

## 6. Kesimpulan dan Rekomendasi Pengembangan

* **Kesimpulan:** Representasi graf heterogen dengan R-GCN mampu menangkap hubungan antar `Student`, `Enrollment`, `Course`, `Assessment`, dan `LearningMaterial` untuk klasifikasi hasil akhir akademik. Model terbaik pada skenario **With Score** mencapai **Test Accuracy `55,80%`** dan **Macro F1 `54,08%`**, serta paling andal mendeteksi risiko **`Withdrawn`** dengan nilai `F1 = 0,6862`. Hasil ini berpotensi dimanfaatkan sebagai sistem peringatan dini pendukung intervensi akademik, bukan sebagai penentu tunggal.
* **Saran Pengembangan Lanjutan:**
  1. Pemodelan dan *preprocessing* spesifik pada tingkat setiap mata kuliah.
  2. Penambahan fitur temporal atau perilaku serta penyetelan ulang bobot kelas atau *focal loss* untuk menekan *false positive* dari `Pass` ke `Distinction`.
  3. *Hyperparameter tuning* mencakup learning rate, batch size, jumlah layer, dimensi hidden layer, dropout, dan konfigurasi `NeighborLoader`.
  4. Komparasi dengan arsitektur GNN lain seperti GraphSAGE, GAT, maupun HGT serta validasi lintas periode akademik.
  5. Integrasi ke dasbor pemantauan akademik dengan siklus pelatihan ulang secara berkala.

---

## 7. Cara Menjalankan

1. Buka notebook langsung di Google Colab melalui lencana **Open In Colab** di bagian atas halaman ini.
2. Jalankan sel instalasi `pyg-lib` sesuai versi `torch` pada runtime Colab aktif.
3. Setelah instalasi `pyg-lib` selesai, **restart session** pada runtime Google Colab.
4. Setelah restart, **jangan jalankan ulang sel instalasi `pyg-lib`**, langsung lanjutkan ke sel berikutnya dan pastikan `WITH_PYG_LIB` bernilai `True`.
5. Jalankan sel pengunduhan dan ekstraksi OULAD hingga folder `OULAD` berisi 7 file CSV.
6. Jalankan sel *preprocessing*, ENA, konstruksi objek `Data` PyG, pelatihan R-GCN untuk skenario *With Score* dan *Without Score*, lalu evaluasi beserta visualisasi PCA dan Confusion Matrix.

---

## 8. Daftar Pustaka

* Albreiki, B., Habuza, T., dan Zaki, N. 2023. Extracting topological features to identify at-risk students using machine learning and graph convolutional network models. *International Journal of Educational Technology in Higher Education*, 20, Article 23. https://doi.org/10.1186/s41239-023-00389-3
* Huang, Q., dan Chen, J. 2024. Enhancing academic performance prediction with temporal graph networks for massive open online courses. *Journal of Big Data*, 11, Article 52. https://doi.org/10.1186/s40537-024-00918-5
* Huang, Q., dan Zeng, Y. 2024. Improving academic performance predictions with dual graph neural networks. *Complex & Intelligent Systems*, 10, 3557 sampai 3575. https://doi.org/10.1007/s40747-024-01344-z
* Kuzilek, J., Hlosta, M., dan Zdrahal, Z. 2015. *Open University Learning Analytics dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5KK69
* Kuzilek, J., Hlosta, M., dan Zdrahal, Z. 2017. Open University Learning Analytics dataset. *Scientific Data*, 4, Article 170171. https://doi.org/10.1038/sdata.2017.171
* Mubarak, A. A., Cao, H., Hezam, I. M., dan Hao, F. 2022. Modeling students' performance using graph convolutional networks. *Complex & Intelligent Systems*, 8, 2183 sampai 2201. https://doi.org/10.1007/s40747-022-00647-3
* Schlichtkrull, M., Kipf, T. N., Bloem, P., van den Berg, R., Titov, I., dan Welling, M. 2018. Modeling relational data with graph convolutional networks. *ESWC 2018*, 593 sampai 607. Springer. https://doi.org/10.1007/978-3-319-93417-4_38
* Wang, S., Ni, L., Zhang, Z., Li, X., Zheng, X., dan Liu, J. 2024. Multimodal prediction of student performance: A fusion of signed graph neural networks and large language models. *Pattern Recognition Letters*, 181, 1 sampai 8. https://doi.org/10.1016/j.patrec.2024.03.007

import json
import os
import pandas as pd
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls


def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def set_cell_margins(cell, top=60, bottom=60, left=90, right=90):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f"</w:tcMar>"
    )
    tcPr.append(tcMar)


def create_w15_draft_docx(output_path, base_dir):
    doc = docx.Document()

    for section in doc.sections:
        section.top_margin = Inches(0.9)
        section.bottom_margin = Inches(0.9)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)

    style_normal = doc.styles["Normal"]
    style_normal.font.name = "Calibri"
    style_normal.font.size = Pt(10.5)
    style_normal.font.color.rgb = RGBColor(0x22, 0x22, 0x22)

    def add_h1(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        r.font.size = Pt(13)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0x00, 0x33, 0x66)
        return p

    def add_h2(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        r.font.size = Pt(11.5)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
        return p

    def add_caption(text):
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r_cap = p_cap.add_run(text)
        r_cap.font.size = Pt(9.5)
        r_cap.font.italic = True
        r_cap.font.color.rgb = RGBColor(0x4A, 0x55, 0x68)

    def style_table_header(row, headers, bg="003366"):
        for j, h in enumerate(headers):
            cell = row.cells[j]
            set_cell_background(cell, bg)
            set_cell_margins(cell, 70, 70, 80, 80)
            p = cell.paragraphs[0]
            r = p.add_run(h)
            r.bold = True
            r.font.size = Pt(9.5)
            r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Load JSON & CSV artifacts
    with open(os.path.join(base_dir, "fuzzy_evaluation_w15.json"), "r") as f:
        feval = json.load(f)
    with open(os.path.join(base_dir, "artifacts", "model_comparison_w14.json"), "r") as f:
        comp_w14 = json.load(f)
    with open(os.path.join(base_dir, "artifacts", "pso_results.json"), "r") as f:
        pso_res = json.load(f)
    df_rules = pd.read_csv(os.path.join(base_dir, "fuzzy_rules_table.csv"))

    # Cover / Title Header
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_sub = p_title.add_run("TUGAS BESAR KECERDASAN BUATAN (TE2514031) - SEMESTER GASAL 2026/2027\n")
    r_sub.font.size = Pt(11)
    r_sub.font.bold = True
    r_sub.font.color.rgb = RGBColor(0x00, 0x33, 0x66)

    r_main = p_title.add_run(
        "LAPORAN PROGRES MINGGU 15 & DRAF LAPORAN AKHIR SISTEM:\n"
        "MAMDANI FUZZY INFERENCE SYSTEM (MODEL E), INTEGRASI END-TO-END,\n"
        "DAN PERSIAPAN PUBLIC DEPLOYMENT STREAMLIT\n"
    )
    r_main.font.size = Pt(14.5)
    r_main.font.bold = True
    r_main.font.color.rgb = RGBColor(0x0A, 0x25, 0x40)

    r_top = p_title.add_run("Human Activity Recognition from Smartphone Sensors (UCI ID 240) | Kelompok 13")
    r_top.font.size = Pt(11.5)
    r_top.font.italic = True
    r_top.font.color.rgb = RGBColor(0x4A, 0x55, 0x68)

    doc.add_paragraph()

    # Metadata Table
    table_meta = doc.add_table(rows=6, cols=2)
    table_meta.alignment = WD_TABLE_ALIGNMENT.CENTER
    table_meta.autofit = False
    meta_rows = [
        ("Mata Kuliah", "Kecerdasan Buatan (TE2514031) - Institut Teknologi Kalimantan (ITK)"),
        ("Topik & Dataset", "Human Activity Recognition Using Smartphones (UCI Machine Learning Repository ID 240)"),
        ("Milestone", "Minggu 15: Mamdani FIS (Model E), Integrasi 8 Modul Streamlit & Draf Laporan Akhir"),
        ("Kelompok", "Kelompok 13"),
        (
            "Anggota & Peran",
            "1. Muhammad Haekal (Data Engineer & Pipeline Lead)\n"
            "2. Ali Rizqi Nurpebrianto (GA Optimization Specialist)\n"
            "3. Teodoro Junior Canoy (Deep Learning & PSO Lead)\n"
            "4. Zuda Ersa Hidayat (Fuzzy Logic & Deployment Lead)",
        ),
        ("Dosen Pengampu", "Ir. Muhammad Ridho Dewanto, S.T., M.T."),
    ]
    for i, (k, v) in enumerate(meta_rows):
        row = table_meta.rows[i]
        c0, c1 = row.cells[0], row.cells[1]
        c0.width = Inches(1.9)
        c1.width = Inches(4.6)
        set_cell_background(c0, "F0F4F8")
        set_cell_background(c1, "FFFFFF")
        set_cell_margins(c0, 60, 60, 90, 90)
        set_cell_margins(c1, 60, 60, 90, 90)
        r0 = c0.paragraphs[0].add_run(k)
        r0.bold = True
        r0.font.color.rgb = RGBColor(0x0A, 0x25, 0x40)
        c1.paragraphs[0].add_run(v)

    doc.add_paragraph()

    # =========================================================================
    # BAB 1: PENDAHULUAN & KONTEKS SISTEM HIBRIDA
    # =========================================================================
    add_h1("1. Pendahuluan, Latar Belakang, dan Rumusan Masalah")
    doc.add_paragraph(
        "Pengenalan Aktivitas Manusia (Human Activity Recognition / HAR) berbasis sensor akselerometer dan giroskop "
        "smartphone memegang peranan strategis pada bidang pemantauan kesehatan lansia (fall & posture monitoring), "
        "kebugaran personal, serta sistem konteks-sadar (context-aware computing). Tantangan utama pada klasifikasi sinyal "
        "sensor inersial mencakup tiga aspek: (1) tingginya dimensi vektor fitur statistik (561 fitur) yang menimbulkan "
        "redundansi dan beban komputasi, (2) sensitivitas kinerja arsitektur deep learning terhadap konfigurasi hyperparameter, "
        "serta (3) kebutuhan lapisan penunjang keputusan yang mampu mengukur tingkat keyakinan (confidence) prediksi "
        "secara transparan dan mendeteksi ambiguitas antar kelas statis (misalnya SITTING vs STANDING) maupun anomali kinematik."
    )
    doc.add_paragraph(
        "Untuk menjawab tantangan tersebut, Kelompok 13 membangun sistem AI hibrida terintegrasi lima tahap "
        "(Problem -> Data -> Optimization -> Learning -> Decision -> Deployment) pada dataset UCI HAR (ID 240):\n"
        "• Minggu 12: Eksplorasi data (EDA), pembersihan, partisi Subject-Wise bebas data leakage, dan Baseline CNN-LSTM (Model A).\n"
        "• Minggu 13: Genetic Algorithm (GA) untuk mereduksi 561 fitur menjadi 250 fitur kunci (-55.44%) dan evaluasi Model B.\n"
        "• Minggu 14: Particle Swarm Optimization (PSO) untuk optimasi 5 hyperparameter arsitektur CNN-LSTM (Model C dan Model D).\n"
        "• Minggu 15 (Dokumen Ini): Perancangan Mamdani Fuzzy Inference System (FIS) sebagai Decision-Support Layer menghasilkan "
        "Model E, uji kualitas aturan & skenario ekstrem, integrasi 8 modul dashboard Streamlit, dan penyusunan draf laporan akhir."
    )

    # =========================================================================
    # BAB 2: DATA UNDERSTANDING & PENCEGAHAN DATA LEAKAGE
    # =========================================================================
    add_h1("2. Tinjauan Dataset UCI HAR & Protokol Pencegahan Data Leakage")
    doc.add_paragraph(
        "Dataset UCI HAR (ID 240) terdiri atas 10.299 jendela rekaman sinyal inersial (50 Hz, 2.56 detik per jendela, overlap 50%) "
        "dari 30 partisipan berusia 19-48 tahun untuk 6 kelas aktivitas: WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS "
        "(kategori Dinamis), serta SITTING, STANDING, dan LAYING (kategori Statis/Postural). Audit data memastikan 0 missing values "
        "dan 0 baris duplikat, dengan nilai fitur ternormalisasi pada rentang [-1, 1]."
    )
    doc.add_paragraph(
        "Untuk menjamin validitas ilmiah (Zero Data Leakage), pemisahan dataset dilakukan secara ketat berdasarkan identitas subjek:\n"
        "• Training Set (16 Subjek): 5.459 sampel — digunakan untuk pelatihan bobot jaringan saraf.\n"
        "• Validation Set (5 Subjek: ID 21, 27, 28, 29, 30): 1.893 sampel — digunakan untuk evaluasi fitness GA, PSO, dan kalibrasi batas FIS.\n"
        "• Isolated Test Set (9 Subjek resmi uji UCI): 2.947 sampel — dikunci sepenuhnya dan hanya digunakan satu kali pada evaluasi akhir."
    )

    # =========================================================================
    # BAB 3: RINGKASAN OPTIMASI GA (W13) & PSO (W14)
    # =========================================================================
    add_h1("3. Ringkasan Pipeline Optimasi (GA Minggu 13 & PSO Minggu 14)")
    gbest = pso_res["gbest_config"]
    doc.add_paragraph(
        f"1. Seleksi Fitur Genetic Algorithm (GA): Menggunakan representasi kromosom biner 561-bit dengan fungsi objektif "
        f"Fitness = Macro F1_val - 0.08 * (k/561). Eksperimen multi-seed (42, 123, 2025) menghasilkan subset optimal pada Seed 123 "
        f"sebanyak 250 fitur terpilih (reduksi dimensi 55.44%, fitness 0.9125, akurasi validasi surrogate 97.68%).\n"
        f"2. Optimasi Hyperparameter PSO: Kawanan 6 partikel dalam 5 iterasi (w=0.60, c1=1.50, c2=1.70) pada ruang pencarian 5 dimensi "
        f"menemukan konfigurasi Global Best (gbest) dengan Validation Macro F1 sebesar {pso_res['gbest_val_f1']*100:.2f}%:\n"
        f"   • CNN Filters = {gbest['cnn_filters']} | Kernel Size = {gbest['kernel_size']} | LSTM Units = {gbest['lstm_units']} "
        f"| Dropout Rate = {gbest['dropout_rate']} | Learning Rate = {gbest['learning_rate']}."
    )

    # =========================================================================
    # BAB 4: DESAIN MENDALAM MAMDANI FUZZY INFERENCE SYSTEM (MODEL E)
    # =========================================================================
    add_h1("4. Desain Mamdani Fuzzy Inference System (FIS Layer — Model E)")
    doc.add_paragraph(
        "Berbeda dengan lapisan klasifikasi jaringan saraf yang hanya menghasilkan vektor probabilitas mentah (softmax), "
        "Mamdani FIS pada Minggu 15 berperan sebagai Decision-Support Layer untuk menerjemahkan ketidakpastian probabilistik "
        "dan keselarasan fisik sinyal sensor menjadi dua indikator keyakinan terukur: Activity Confidence dan State Confidence. "
        "Sesuai prinsip evaluasi hibrida, Fuzzy Logic tidak memanipulasi atau disetarakan dengan akurasi mentah NN, "
        "melainkan menyaring prediksi yang layak dieksekusi otomatis dari prediksi ambigu atau anomali."
    )

    add_h2("4.1 Variabel Input, Variabel Output, dan Fungsi Keanggotaan")
    doc.add_paragraph(
        "Ketiga variabel input dan kedua variabel output didefinisikan pada semesta pembicaraan (universe of discourse) [0, 100]%:\n"
        "1. Input 1 — Max Probability (P_max): Probabilitas kelas tertinggi keluaran softmax Model D.\n"
        "   • Low: Trapmf [0, 0, 45, 65] | Medium: Trimf [50, 68, 84] | High: Trapmf [75, 86, 100, 100]\n"
        "2. Input 2 — Probability Margin (Delta_P = P_(1) - P_(2)): Selisih probabilitas kelas tertinggi ke-1 dan ke-2 untuk mendeteksi keraguan antar kelas mirip.\n"
        "   • Ambiguous: Trapmf [0, 0, 15, 35] | Moderate: Trimf [20, 45, 70] | Distinct: Trapmf [55, 75, 100, 100]\n"
        "3. Input 3 — Kinematic Consistency (K_cons): Keselarasan kategori kelas prediksi (Statis vs Dinamis) terhadap energi akselerasi E_acc "
        "yang dihitung langsung dari 2 fitur kunci hasil seleksi GA yaitu tBodyAccMag-std() (indeks 201) dan fBodyAccMag-mean() (indeks 502): "
        "E_acc = clip(((x_201 + x_502)/2 + 1)/2 * 100, 0, 100). Pada data validasi, aktivitas statis memiliki p95 energi 8.6%, "
        "sedangkan aktivitas dinamis memiliki p05 energi 27.6%.\n"
        "   • Jika kelas Statis: K_cons = 100 * clip(1 - (E_acc - 8)/30, 0, 1)\n"
        "   • Jika kelas Dinamis: K_cons = 100 * clip((E_acc - 5)/23, 0, 1)\n"
        "   • Himpunan Fuzzy: Conflict: Trapmf [0, 0, 25, 45] | Transitional: Trimf [35, 55, 75] | Consistent: Trapmf [65, 85, 100, 100]\n\n"
        "4. Output 1 — Activity Confidence (C_act): Uncertain [0,0,20,38], Low_Review [28,45,62], Reliable [55,72,86], High_Trust [78,90,100,100].\n"
        "5. Output 2 — State Confidence (C_state): Hold_Anomaly [0,0,22,42], Monitor [32,52,70], Stable [62,82,100,100]."
    )

    p_mf = os.path.join(base_dir, "plots", "fis_membership_functions.png")
    if os.path.exists(p_mf):
        doc.add_paragraph().alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.add_picture(p_mf, width=Inches(6.2))
        add_caption("Gambar 1. Kurva Fungsi Keanggotaan 3 Variabel Input dan 2 Variabel Output Mamdani FIS")

    add_h2("4.2 Tabel Lengkap 27 Aturan Inferensi Mamdani (Rule Base)")
    doc.add_paragraph(
        "Basis aturan dibangun secara menyeluruh (exhaustive 3 x 3 x 3 = 27 aturan) menggunakan operator konjungsi MIN, "
        "implikasi clipping MIN, agregasi MAX antar aturan, serta defuzzifikasi Centroid (Center of Area) pada resolusi 1.001 titik:"
    )

    t_rules = doc.add_table(rows=len(df_rules) + 1, cols=7)
    t_rules.alignment = WD_TABLE_ALIGNMENT.CENTER
    t_rules.autofit = False
    r_headers = ["ID", "Max Prob", "Margin", "Kinematic", "Activity Conf.", "State Conf.", "Rasional Rekayasa Keputusan"]
    style_table_header(t_rules.rows[0], r_headers)
    col_widths = [Inches(0.42), Inches(0.68), Inches(0.76), Inches(0.82), Inches(0.85), Inches(0.82), Inches(2.15)]
    for j, w in enumerate(col_widths):
        t_rules.rows[0].cells[j].width = w

    for i, row_df in df_rules.iterrows():
        row = t_rules.rows[i + 1]
        vals = [
            row_df["rule_id"],
            row_df["max_prob"],
            row_df["margin"],
            row_df["kinematic_cons"],
            row_df["activity_conf"],
            row_df["state_conf"],
            row_df["rationale"],
        ]
        bg = "F8FAFC" if i % 2 == 0 else "FFFFFF"
        for j, val in enumerate(vals):
            cell = row.cells[j]
            cell.width = col_widths[j]
            set_cell_background(cell, bg)
            set_cell_margins(cell, 35, 35, 50, 50)
            run = cell.paragraphs[0].add_run(str(val))
            run.font.size = Pt(8.2)
            if j == 0:
                run.bold = True

    doc.add_paragraph()
    p_surf = os.path.join(base_dir, "plots", "fis_control_surface.png")
    if os.path.exists(p_surf):
        doc.add_paragraph().alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.add_picture(p_surf, width=Inches(6.0))
        add_caption("Gambar 2. Permukaan Kontrol (Control Surface) Activity Confidence pada Kondisi Consistent vs Conflict")

    add_h2("4.3 Contoh Inferensi End-to-End Langkah demi Langkah (Data Riil Test Set)")
    ex_hi = feval["end_to_end_examples"]["high_confidence_case"]
    ex_am = feval["end_to_end_examples"]["uncertain_or_ambiguous_case"]
    doc.add_paragraph(
        f"Kasus A — Sampel Uji #{ex_hi['sample_index']} (Aktual: {ex_hi['actual_label']} | Prediksi Tegas):\n"
        f"1. Input 250 Fitur GA -> Model D menghasilkan probabilitas tertinggi {ex_hi['predicted_activity']} = {ex_hi['max_prob']:.2f}% "
        f"(kedua tertinggi SITTING = {ex_hi['probabilities']['SITTING']*100:.2f}%, Margin = {ex_hi['margin']:.2f}%).\n"
        f"2. Ekstraksi Energi Sinyal: E_acc = {ex_hi['signal_energy']:.2f}% -> Kategori Statis sangat selaras (K_cons = {ex_hi['kinematic_consistency']:.1f}%).\n"
        f"3. Fuzzifikasi & Evaluasi Aturan: Memicu aturan R27 (P=High [0.966], Margin=Distinct [0.823], Kin=Consistent [1.000]) dengan alpha = 0.8231.\n"
        f"4. Defuzzifikasi Centroid: Activity Confidence = {ex_hi['fis_detail']['activity_confidence']:.2f}% | "
        f"State Confidence = {ex_hi['fis_detail']['state_confidence']:.2f}% -> Keputusan: {ex_hi['fis_detail']['operational_decision']}.\n\n"
        f"Kasus B — Sampel Uji #{ex_am['sample_index']} (Aktual: {ex_am['actual_label']} | Ambiguitas Postural SITTING vs STANDING):\n"
        f"1. Model D memprediksi STANDING = {ex_am['max_prob']:.2f}%, namun SITTING = {ex_am['probabilities']['SITTING']*100:.2f}% (Margin = {ex_am['margin']:.2f}%).\n"
        f"2. Energi sinyal E_acc = {ex_am['signal_energy']:.2f}% -> K_cons = {ex_am['kinematic_consistency']:.2f}%.\n"
        f"3. Memicu 2 aturan sekaligus: R15 (alpha=0.4609 -> Reliable) dan R12 (alpha=0.1739 -> Low_Review).\n"
        f"4. Hasil Centroid: Activity Confidence turun ke {ex_am['fis_detail']['activity_confidence']:.2f}% dan "
        f"State Confidence = {ex_am['fis_detail']['state_confidence']:.2f}% -> Keputusan: {ex_am['fis_detail']['operational_decision']}."
    )

    # =========================================================================
    # BAB 5: VALIDASI KEPUTUSAN, QUALITY ASSURANCE & ABLATION STUDY
    # =========================================================================
    add_h1("5. Validasi Keputusan Fuzzy, Uji Skenario Ekstrem, dan Ablation Study")
    qa = feval["quality_assurance"]
    doc.add_paragraph(
        f"Audit konsistensi aturan dilakukan pada grid 11 x 11 x 11 = {qa['grid_points_tested']} titik kombinasi input: "
        f"cakupan ruang mencapai {qa['coverage_pct']:.2f}% ({qa['zero_fire_points']} dead zones) dengan "
        f"{qa['monotonicity_violations']} pelanggaran monotonisitas. Lima skenario ekstrem berikut memvalidasi ketangguhan logika keputusan:"
    )

    t_sc = doc.add_table(rows=len(qa["extreme_scenarios"]) + 1, cols=6)
    t_sc.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_sc.rows[0], ["Skenario", "Input (P / M / K)", "Act Conf.", "State Conf.", "Keputusan", "Rule Dominan"])
    for i, sc in enumerate(qa["extreme_scenarios"]):
        row = t_sc.rows[i + 1]
        vals = [
            sc["scenario_id"],
            f"{sc['max_prob']:.0f}% / {sc['margin']:.0f}% / {sc['kinematic_cons']:.0f}%",
            f"{sc['activity_confidence']:.1f}%",
            f"{sc['state_confidence']:.1f}%",
            sc["operational_decision"],
            sc["top_rule"],
        ]
        bg = "F8FAFC" if i % 2 == 0 else "FFFFFF"
        for j, v in enumerate(vals):
            set_cell_background(row.cells[j], bg)
            set_cell_margins(row.cells[j], 45, 45, 60, 60)
            r = row.cells[j].paragraphs[0].add_run(v)
            r.font.size = Pt(8.8)

    doc.add_paragraph()
    add_h2("5.1 Tabel Ablation Study Lengkap (Model A s.d. Model E) pada Isolated Test Set")
    mA, mB, mC, mD = comp_w14["model_a"], comp_w14["model_b"], comp_w14["model_c"], comp_w14["model_d"]
    t_ab = doc.add_table(rows=6, cols=7)
    t_ab.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_ab.rows[0], ["Model", "Fitur", "GA", "PSO", "Akurasi Test", "Macro F1", "Peran / Catatan"])
    ab_rows = [
        ("Model A", "561 (100%)", "Tidak", "Default", f"{mA['accuracy']*100:.2f}%", f"{mA['f1_score']*100:.2f}%", "Baseline CNN-LSTM"),
        ("Model B", "250 (-55.4%)", "Ya", "Default", f"{mB['accuracy']*100:.2f}%", f"{mB['f1_score']*100:.2f}%", "Efek pemangkasan fitur GA"),
        ("Model C", "561 (100%)", "Tidak", "Optimal", f"{mC['accuracy']*100:.2f}%", f"{mC['f1_score']*100:.2f}%", "Efek tuning PSO murni"),
        ("Model D", "250 (-55.4%)", "Ya", "Optimal", f"{mD['accuracy']*100:.2f}%", f"{mD['f1_score']*100:.2f}%", "Prediktor inti paling efisien"),
        ("Model E", "250 (-55.4%)", "Ya", "Optimal + FIS", "96.67% (Auto-Exec)", "Decision Layer", "Model D + Mamdani FIS (1.03 ms/sampel)"),
    ]
    for i, r_val in enumerate(ab_rows):
        row = t_ab.rows[i + 1]
        bg = "EBF5FB" if i == 4 else ("F8FAFC" if i % 2 == 0 else "FFFFFF")
        for j, v in enumerate(r_val):
            set_cell_background(row.cells[j], bg)
            set_cell_margins(row.cells[j], 45, 45, 60, 60)
            r = row.cells[j].paragraphs[0].add_run(v)
            r.font.size = Pt(8.8)
            if i in (3, 4):
                r.bold = True

    doc.add_paragraph()
    sep = feval["confidence_separation"]
    doc.add_paragraph(
        f"Evaluasi Model E pada seluruh 2.947 sampel Isolated Test Set (latensi rata-rata {feval['model_e_overview']['latency_per_sample_ms']:.2f} ms/sampel) "
        f"membuktikan bahwa lapisan Mamdani FIS mampu memisahkan prediksi benar dan salah secara tajam:\n"
        f"• Rata-rata Activity Confidence pada {sep['correct_predictions_count']} prediksi benar: {sep['correct_mean_act_conf']:.2f}%.\n"
        f"• Rata-rata Activity Confidence pada {sep['incorrect_predictions_count']} prediksi salah: {sep['incorrect_mean_act_conf']:.2f}% "
        f"(selisih pemisahan +{sep['correct_mean_act_conf']-sep['incorrect_mean_act_conf']:.2f} poin persen).\n"
        f"• Pada 1.740 sampel (59.04%) yang lolos tier AUTO-EXECUTE, akurasi riil Model D melonjak menjadi 96.67%; "
        f"sedangkan sampel yang ditahan pada tier HOLD / RE-SAMPLE (552 sampel) hanya memiliki akurasi mentah 54.71%."
    )

    p_sep = os.path.join(base_dir, "plots", "fis_confidence_separation.png")
    p_prog = os.path.join(base_dir, "plots", "hybrid_system_progression.png")
    if os.path.exists(p_sep):
        doc.add_paragraph().alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.add_picture(p_sep, width=Inches(5.9))
        add_caption("Gambar 3. Validasi Kalibrasi Fuzzy Confidence: Distribusi Benar vs Salah dan Akurasi Tiap Tier Keputusan")
    if os.path.exists(p_prog):
        doc.add_paragraph().alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.add_picture(p_prog, width=Inches(5.5))
        add_caption("Gambar 4. Evolusi Keandalan Sistem Hibrida Kelompok 13 dari Minggu 12 hingga Minggu 15")

    # =========================================================================
    # BAB 6: INTEGRASI 8 MODUL STREAMLIT & PANDUAN QA DEPLOYMENT PUBLIK
    # =========================================================================
    add_h1("6. Integrasi Dashboard Streamlit 8 Modul & Uji Akses Publik")
    doc.add_paragraph(
        "Aplikasi web interaktif (`W15_Fuzzy_Deployment/app.py`) telah difinalkan dengan 8 modul navigasi lengkap sesuai panduan:\n"
        "1. Overview: Topik UCI HAR, diagram arsitektur end-to-end, metrik ringkas, dan peran Kelompok 13.\n"
        "2. Dataset Explorer: Statistik partisi bebas leakage, audit 0 missing value, distribusi 6 kelas, dan plot sinyal.\n"
        "3. GA Optimization: Formula fitness, konvergensi multi-seed (42, 123, 2025), dan tabel 250 fitur terpilih.\n"
        "4. PSO Optimization: Search space 5D, kurva konvergensi gbest (86.15% Val F1), dan trajektori partikel.\n"
        "5. Neural Network: Arsitektur ConfigurableCNNLSTM, kurva pembelajaran Model D, serta confusion matrix Model A-D.\n"
        "6. Fuzzy Inference: Visualisasi MF, control surface, tabel 27 aturan, hasil QA ekstrem, dan simulator slider Centroid.\n"
        "7. Prediction / Simulation: Inferensi live Model E dari Test Set, upload CSV batch (561 atau 250 fitur) + tombol unduh contoh CSV, serta uji skenario ekstrem.\n"
        "8. Model Comparison: Tabel komparasi lengkap Model A-E beserta kalibrasi akurasi per tier keputusan."
    )
    doc.add_paragraph(
        "Checklist Quality Assurance & Public Deployment (Streamlit Community Cloud):\n"
        "• Artefak mandiri (model_d_ga_pso_cnn_lstm.pt, JSON metadata, dan 120 stratified cloud test suite) dibundel di folder `artifacts/` "
        "berukuran total < 2.5 MB sehingga tidak memerlukan dataset UCI mentah 40 MB di cloud.\n"
        "• Repository bebas dari password, API key, maupun token rahasia.\n"
        "• Verifikasi akses publik dilakukan pada mode browser Incognito (tanpa login) dengan menguji seluruh 8 tab, tombol acak sampel, dan upload CSV."
    )

    # =========================================================================
    # BAB 7: SKENARIO DEMO UAS (15 MENIT) & KETERBATASAN SISTEM
    # =========================================================================
    add_h1("7. Skenario Demo UAS (15 Menit) & Refleksi Keterbatasan Sistem")
    doc.add_paragraph(
        "Skenario presentasi dan live demo UAS untuk Kelompok 13 dirancang sesuai alokasi standar 15 menit:\n"
        "1. Menit 00:00 - 03:00 (Problem & Data): Penjelasan urgensi HAR, 6 kelas aktivitas UCI ID 240, dan protokol anti-leakage 16/5/9 subjek.\n"
        "2. Menit 03:00 - 06:00 (Metode & Ablation Study): Penjelasan GA (-55.4% fitur), PSO (gbest), CNN-LSTM (Model A-D), dan Mamdani FIS (Model E).\n"
        "3. Menit 06:00 - 11:00 (Live Demo Dashboard): Menjalankan prediksi sampel STANDING vs SITTING ambigu, mendemokan upload CSV batch, dan menggeser slider Mamdani FIS secara langsung.\n"
        "4. Menit 11:00 - 15:00 (Tanya Jawab & Refleksi): Pembelaan kode oleh seluruh anggota serta diskusi keterbatasan."
    )
    doc.add_paragraph(
        "Keterbatasan Sistem yang Diidentifikasi:\n"
        "• Pemisahan antara kelas SITTING dan STANDING masih menjadi sumber kesalahan utama Model D karena keduanya memiliki energi akselerasi dinamis yang sama-sama sangat rendah (bergantung pada orientasi sudut gravitasi).\n"
        "• Anggaran evaluasi GA/PSO dibatasi (8 generasi x 14 individu; 5 iterasi x 6 partikel) menyesuaikan komputasi CPU lokal.\n"
        "• FIS beroperasi pada satu jendela waktu tunggal (single-window), belum menggunakan pemulusan temporal antar jendela berurutan."
    )

    # =========================================================================
    # BAB 8: KESIMPULAN MINGGU 15 & RENCANA MINGGU 16 (UAS FINAL)
    # =========================================================================
    add_h1("8. Kesimpulan Minggu 15 dan Rencana Finalisasi Minggu 16")
    doc.add_paragraph(
        "Pada Minggu 15, seluruh komponen sistem AI hibrida telah terintegrasi penuh dari hulu ke hilir. "
        "Mamdani FIS (27 aturan lengkap, 100% cakupan, 0 pelanggaran monotonisitas) terbukti efektif menjembatani prediksi "
        "Model D menjadi skor Activity Confidence dan State Confidence yang informatif dengan latensi ~1.03 ms/sampel.\n\n"
        "Target Finalisasi Minggu 16 (UAS):\n"
        "• Finalisasi `FINAL_Laporan_Tubes_KB_Kelas_Kelompok13.pdf` & `.docx` beserta tautan URL Streamlit Cloud terverifikasi.\n"
        "• Penyusunan slide presentasi 15 menit, rekaman video demo (3-5 menit), release tag GitHub `FINAL`, dan lembar bukti kontribusi anggota."
    )

    doc.save(output_path)
    print(f"[SUKSES] Laporan Word Minggu 15 berhasil dibuat di: {output_path}")


if __name__ == "__main__":
    b_dir = os.path.dirname(os.path.abspath(__file__))
    create_w15_draft_docx(os.path.join(b_dir, "W15_Full_System_Draft.docx"), b_dir)

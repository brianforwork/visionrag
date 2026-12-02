"""Build the six-page final report from the released, verified research evidence."""
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Flowable

ROOT = Path(__file__).resolve().parents[1]
BLUE = colors.HexColor('#285E87')
INK = colors.HexColor('#20262D')
GRAY = colors.HexColor('#56616C')


class ResultChart(Flowable):
    def __init__(self, rows):
        Flowable.__init__(self)
        self.width, self.height, self.rows = 468, 165, rows

    def draw(self):
        c = self.canv
        left, bottom, width, height = 35, 30, 420, 115
        for tick in (0, 20, 40, 60, 80, 100):
            y = bottom + height * tick / 100
            c.setStrokeColor(colors.HexColor('#DFE4E9'))
            c.line(left, y, left + width, y)
            c.setFillColor(GRAY); c.setFont('Arial', 8)
            c.drawRightString(left-6, y-3, f'{tick}%')
        names = ['Pretrained', 'Standard', 'Hard', 'Random']
        for i, (row, name) in enumerate(zip(self.rows, names)):
            x = left + 22 + i * 105
            val = 100 * row['recall_at_5']
            c.setFillColor(BLUE if i in (1, 2) else colors.HexColor('#A9B2BB'))
            c.rect(x, bottom, 58, height*val/100, fill=1, stroke=0)
            sd = 100 * (row['recall_at_5_sample_std'] or 0)
            mid = x + 29
            if sd:
                c.setStrokeColor(INK)
                lo, hi = bottom + height*(val-sd)/100, bottom + height*(val+sd)/100
                c.line(mid, lo, mid, hi); c.line(mid-4, lo, mid+4, lo); c.line(mid-4, hi, mid+4, hi)
            c.setFillColor(INK); c.setFont('Arial-Bold', 9)
            c.drawCentredString(mid, bottom+height*(val+sd)/100+7, f'{val:.1f}')
            c.setFont('Arial', 9); c.drawCentredString(mid, 12, name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repository-url')
    parser.add_argument('--font-dir', type=Path, help='Optional folder containing Arial TTF files')
    args = parser.parse_args()
    fonts = args.font_dir or Path('/System/Library/Fonts/Supplemental')
    filenames = [('Arial', 'Arial.ttf'), ('Arial-Bold', 'Arial Bold.ttf'), ('Arial-Italic', 'Arial Italic.ttf')]
    if not (fonts / 'Arial.ttf').exists():
        import reportlab
        fonts = Path(reportlab.__file__).parent / 'fonts'
        filenames = [('Arial', 'Vera.ttf'), ('Arial-Bold', 'VeraBd.ttf'), ('Arial-Italic', 'VeraIt.ttf')]
    for name, filename in filenames:
        pdfmetrics.registerFont(TTFont(name, str(fonts / filename)))
    pdfmetrics.registerFontFamily('Arial', normal='Arial', bold='Arial-Bold', italic='Arial-Italic', boldItalic='Arial-Bold')
    styles = {
        'title': ParagraphStyle('title', fontName='Arial-Bold', fontSize=20, leading=25, textColor=INK, spaceAfter=9),
        'meta': ParagraphStyle('meta', fontName='Arial', fontSize=10, leading=14, textColor=GRAY, spaceAfter=13),
        'h1': ParagraphStyle('h1', fontName='Arial-Bold', fontSize=14, leading=18, textColor=BLUE, spaceBefore=11, spaceAfter=7),
        'h2': ParagraphStyle('h2', fontName='Arial-Bold', fontSize=11, leading=15, textColor=INK, spaceBefore=9, spaceAfter=5),
        'body': ParagraphStyle('body', fontName='Arial', fontSize=10.2, leading=14.2, textColor=INK, spaceAfter=7),
        'caption': ParagraphStyle('caption', fontName='Arial-Italic', fontSize=8.5, leading=11.5, textColor=GRAY, spaceAfter=9),
        'cell': ParagraphStyle('cell', fontName='Arial', fontSize=9.2, leading=12.5, textColor=INK),
        'ref': ParagraphStyle('ref', fontName='Arial', fontSize=8.4, leading=11.2, textColor=INK, spaceAfter=6),
        'code': ParagraphStyle('code', fontName='Courier', fontSize=8, leading=11, textColor=INK, spaceAfter=8),
    }
    story = []
    def p(text, style='body'):
        story.append(Paragraph(text, styles[style]))
    def table(rows, widths):
        data = [[Paragraph(str(v), styles['cell']) for v in row] for row in rows]
        t = Table(data, colWidths=widths, hAlign='LEFT', repeatRows=1)
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#EAF1F6')),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('LEFTPADDING', (0, 0), (-1, -1), 8), ('RIGHTPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 6), ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('LINEBELOW', (0, 0), (-1, 0), 0.6, colors.HexColor('#BACAD6')),
            ('LINEBELOW', (0, 1), (-1, -1), 0.3, colors.HexColor('#DFE4E9')),
        ]))
        story.extend([t, Spacer(1, 9)])
    def page():
        story.append(PageBreak())
    results = json.loads((ROOT/'results/audit/verified_results.json').read_text())
    summary = json.loads((ROOT/'results/test/summary.json').read_text())
    audit = json.loads((ROOT/'results/audit/audit_summary.json').read_text())

    p('VisionRAG: Do Hard Negatives Help<br/>Retrieve Document Pages?', 'title')
    p('Dung Ho | Generative AI | University of South Florida<br/>Final project report | December 2026', 'meta')
    if args.repository_url:
        p(f'Repository: <link href="{escape(args.repository_url)}" color="#285E87">{escape(args.repository_url)}</link>', 'meta')
    p('Abstract', 'h1')
    p('This project tests whether hard-negative contrastive fine-tuning improves text-based retrieval of visually rich document pages. VisionRAG extracts page text with Tesseract, encodes the first 256 tokens with all-MiniLM-L6-v2, and ranks pages by cosine similarity. The experiment compares pretrained MiniLM, standard in-batch training, and training with one extra hard or random negative. On a fixed ViDoRe energy test pool of 100 questions and 971 pages, mean Recall@5 was 76.00% pretrained, 81.00% standard, 79.00% hard, and 80.67% random. Hard negatives had slightly higher mean MRR@10 than standard, but did not improve the primary Recall@5 metric. Paired confidence intervals include zero in each seed. Qualitative review identifies OCR corruption, truncation, and uncertain relevance as plausible limitations, without establishing why the methods differ.')
    p('1. Problem and research question', 'h1')
    p('Retrieval-augmented generation relies on finding useful evidence before an answer can be produced. A document page can mix prose, tables, figures, and layout cues. Text extraction makes such pages accessible to a small text encoder, but also discards information. For example, a question about the county of the Greenmount Road projects must retrieve the appropriate highway table rather than a similar table from another project.')
    p('<b>Research question:</b> Under matched query-positive exposures and optimization steps, does adding pretrained-mined hard negatives improve held-out page-level Recall@5 over standard in-batch training? The hypothesis is unsupported if the improvement is absent or not robust across seeds and relevance review. VisionRAG evaluates the retrieval stage only; it does not evaluate generated answers or claim to reproduce a visual-language retrieval model.')
    p('2. Related work and approach', 'h1')
    p('ColPali introduces direct visual page embeddings and the ViDoRe benchmark, motivating retrieval beyond plain document text [1]. The present project instead studies a controlled OCR-plus-text baseline on an energy slice of that data [2, 3]. MiniLM provides a compact pretrained text embedding model [4]. The custom contrastive objective follows the in-batch ranking formulation documented by Sentence Transformers [5], with masking of other known positives and optional explicit negatives. The contribution is the controlled comparison and evidence-backed failure analysis, rather than a new architecture.')

    page()
    p('3. Data and controlled methodology', 'h1')
    p('3.1 Frozen data preparation', 'h2')
    p('Development uses the synthetic energy subset of <i>vidore/colpali_train_set</i>; test uses <i>vidore/syntheticDocQA_energy_test</i> [2, 3]. Only pixels and questions are imported. Answers and generation prompts never become page text. Invalid questions are skipped, usable unqueried pages remain as distractors, and empty OCR pages are removed.')
    table([['Split', 'Questions', 'Pages', 'Documents'], ['Train', '2,000', '3,426', '553'], ['Validation', '300', '428', '83'], ['Test', '100', '971', '87']], [145, 100, 100, 123])
    p('Table 1. Actual prepared counts. The planned 500-question test cap was not reached: this energy source supplies 100 distinct annotated questions. All methods use the same complete 971-page test pool.', 'caption')
    p('Documents sharing exact normalized OCR text or image pixels are grouped before splitting. Development/test overlap and duplicate normalized question text are controlled. Near-duplicate removal is not guaranteed. The publisher describes synthetic training data as unrestricted; the test card declares MIT [2, 3]. Page images and full OCR corpora are not redistributed.')
    p('3.2 Page representations and training', 'h2')
    p('The pipeline is page image, Tesseract OCR, first 256 tokenizer tokens, shared MiniLM query/page encoder, normalized embeddings, and exact cosine ranking. Training uses one stable labeled positive per query. The loss is cross-entropy over cosine scores divided by temperature 0.05. Other known positives are masked; repeated candidate IDs are encoded once. In-batch pages of unknown relevance can still be false negatives.')
    table([['Variant', 'Negatives available during training'], ['Pretrained', 'No project fine-tuning'], ['Standard', 'Other positive pages in the query batch'], ['Hard', 'In-batch pages plus one mined similar eligible page per query'], ['Random', 'In-batch pages plus one uniformly sampled eligible page per query']], [100, 368])
    p('The fixed miner is pretrained MiniLM, not a seed-specific trained checkpoint. It searches training pages only and excludes known relevant documents. Hard and random sampling use the same eligible pool. All trained methods start from the same pinned model, use seeds 42/43/44, 250 steps, actual query batch 8, AdamW, learning rate 0.00002, weight decay 0.01, and 25 warmup steps. Each run has 2,000 query-positive exposures; this does not imply each unique training query is seen exactly once.')
    p('Query batches, initialization, configuration, text limit and exposures are matched within seed. Extra negatives add encoding work, so compute is not exactly equal. Hardware: one 24 GB Titan RTX on GAIVI GPU42, Python 3.11.18, PyTorch 2.5.1+cu124.')

    page()
    p('4. Evaluation and main results', 'h1')
    p('The full training suite was evaluated on validation before the frozen saved checkpoints were finalized on test. No additional test-based training or seed selection is claimed. The test comparison contains ten evaluations: one pretrained evaluation and nine trained runs. Dataset, page-pool and query fingerprints agree across them. Recomputing metrics from the saved per-query rankings reproduces the recorded results.')
    p('<b>Recall@5</b> averages the fraction of labeled relevant pages found in the first five results. Each test query has one labeled positive, so Recall@5 equals Hit@5 here. <b>MRR@10</b> averages the reciprocal rank of the first labeled positive in the top ten; a miss contributes zero. Both metrics are higher-is-better. These labels measure relevance to the benchmark, not answer-generation correctness.')
    rows = [['Method', 'Recall@5 (%)', 'MRR@10']]
    for row in results['table']:
        name = {'pretrained':'Pretrained', 'standard':'Standard', 'hard':'Hard', 'random':'Random'}[row['method']]
        r = f"{row['recall_at_5']*100:.2f}"
        m = f"{row['mrr_at_10']:.4f}"
        if row['method'] == 'pretrained':
            r += ' (fixed)'; m += ' (fixed)'
        else:
            r += f" +/- {row['recall_at_5_sample_std']*100:.2f}"
            m += f" +/- {row['mrr_at_10_sample_std']:.4f}"
        rows.append([name, r, m])
    table(rows, [120, 150, 198])
    p('Table 2. Test means +/- sample standard deviation across three training seeds. Pretrained is a single fixed evaluation, not three independent observations. Source: results/test/summary.json.', 'caption')
    story.append(ResultChart(results['table']))
    p('Figure 1. Recall@5 on the fixed test set. Error bars show training-seed sample SD, not test-population confidence intervals. The value axis begins at zero.', 'caption')
    p('Standard training improves mean Recall@5 by 5.00 percentage points over pretrained MiniLM. Hard negatives improve by 3.00 points over pretrained, but trail standard by 2.00 points. Random negatives trail standard by only 0.33 points. These are descriptive differences for this data and budget, not evidence of universal method ordering.')
    p('Hard negatives have mean MRR@10 of 0.7157 versus 0.7061 for standard, a difference of about 0.0096. That gain is not consistent in sign across seeds, and random has the highest mean MRR at 0.7175. The two metrics therefore tell different parts of the story: finding the relevant page within five results versus rewarding its position within ten. The primary Recall hypothesis is not supported.')

    page()
    p('5. Ablations, seed robustness and cost', 'h1')
    p('The completed ablation isolates the extra-negative policy. Standard removes the extra explicit negative while retaining in-batch negatives. Random adds an eligible page without similarity-based mining. Hard selects a similar eligible page. Relative to random, hard loses about 1.67 percentage points in mean Recall@5 and 0.0018 MRR@10. This provides no demonstrated advantage for the mining strategy in the tested setting. It does not isolate every effect of candidate composition or prove that hard negatives are generally ineffective.')
    table([['Seed', 'Standard R@5', 'Hard R@5', 'Random R@5', 'Hard - std.'], *[
        [str(seed), f"{next(r for r in summary['per_run'] if r['seed']==seed and r['variant']=='standard')['recall_at_5']*100:.0f}%", f"{next(r for r in summary['per_run'] if r['seed']==seed and r['variant']=='hard')['recall_at_5']*100:.0f}%", f"{next(r for r in summary['per_run'] if r['seed']==seed and r['variant']=='random')['recall_at_5']*100:.0f}%", f"{d['recall_at_5']*100:+.0f} pp"]
        for seed, d in zip((42,43,44), summary['hard_minus_standard_per_seed'])]], [52, 108, 96, 105, 107])
    p('Table 3. Per-seed Recall@5 and matched-seed differences. The negative point estimate occurs in all three seeds; this alone is not a statistical significance test.', 'caption')
    p('To account for dependent questions about the same documents, the comparison uses 5,000 paired document-cluster percentile bootstrap replicates over 41 relevant-document groups. The 87 candidate test documents and 41 relevant bootstrap groups are different counts. Each interval is conditional on the corresponding trained pair. Training randomness is reported separately through seed SD.')
    table([['Seed', 'Hard - standard (pp)', '95% bootstrap interval (pp)'], *[
        [str(r['seed']), f"{r['delta']*100:+.2f}", f"[{r['ci95'][0]*100:+.2f}, {r['ci95'][1]*100:+.2f}]"] for r in results['recall_difference_intervals']]], [68, 175, 225])
    p('Table 4. All three intervals include zero. The data do not establish a Recall benefit or statistically conclusive harm. Small numbers of independent document groups limit precision.', 'caption')
    p('Measured training-loop times averaged 28.4 seconds for standard, 34.9 for hard and 35.3 for random. The nine loops together took about 295.7 seconds. These timings exclude setup, OCR, download, queueing, mining and evaluation, and should not be interpreted as end-to-end runtimes. Data preparation itself recorded 2,553.5 seconds (about 42.6 minutes) using 32 OCR workers. Those measurements show why more GPU power would not have accelerated every project stage.')
    p('No chunking, rotation-correction, alternative miner, longer-context or visual-encoder ablation was run. Such changes are future experiments rather than completed evidence. The comparison is limited to one extra negative per query, a fixed pretrained miner, a short optimization budget and a small energy-domain test.')

    page()
    p('6. Failure analysis and qualitative review', 'h1')
    p('Fifty sampled training negatives and forty test questions were reviewed against source-page images and OCR text. This is one qualitative review pass, not independent adjudication. The forty questions cover thirty-six unique pages; repeated pages and small subgroups limit generalization. All forty sampled labeled pages were judged relevant. Page-type counts were 21 text, 8 table, 3 figure and 8 mixed questions.')
    table([['Review', 'Observed counts'], ['50 mined negatives', '42 no answer found; 7 ambiguous; 1 likely false negative'], ['40 evaluation questions', '16 readable; 23 with layout/structure loss; 1 severely corrupted']], [145, 323])
    p('Table 5. Descriptive audit judgments. The seven ambiguous cases are not confirmed false negatives, and extraction labels are not a measured OCR character-error rate.', 'caption')
    p('6.1 Corrupted extraction: greenhouse gas table', 'h2')
    p('Question: <i>What are the major greenhouse gases mentioned in the table?</i> The original table is rotated, and its extracted text is largely garbled. Every evaluated model misses the labeled page in the top ten. This illustrates an upstream representation failure: fine-tuning cannot rely on headers that are absent from its input. It does not prove that OCR explains the aggregate hard-minus-standard difference. Trace: query fb7d5115c4704351d4189e19, page 3c80f264e3fc377b199829ee.')
    p('6.2 Truncation: reaction vessel conditions', 'h2')
    p('Question: <i>At what temperature and pressure conditions is the reaction vessel maintained?</i> The complete page states 200 C and 34.5 bar, but the direct passage occurs beyond the 256-token prefix. The page has 620 tokenizer tokens including special tokens. Every evaluated model misses it in the top ten. Trace: query ade8c54b74728eb80bab90a1, page 2e0702c093453c82e34b4f1b.')
    p('Across the complete test pool, 733 of 971 pages (75.49%) exceed 256 tokens. This counts candidate pages, not questions whose answers were lost; some pages remain retrievable from titles or nearby vocabulary. Removing the one reviewed severely corrupted-page query post hoc gives standard 81.82% and hard 79.80% Recall@5 on 99 questions. The primary result remains the original 100-query comparison.')
    p('6.3 A balanced example and uncertain negatives', 'h2')
    p('Hard negatives can help individual queries. For the question about the importance of accurately estimating available PV power, standard seed 42 ranks the labeled page seventh while hard seed 42 ranks it fifth; pretrained ranks it fourth and random sixth. This is an illustrative case, not a method-level advantage (query ba07e92f131780e4aa5dbe12). Conversely, generic questions can make several unlabeled pages plausible answers. The likely false negative and seven ambiguous judgments motivate better relevance review, but no rerun establishes their causal effect.')

    page()
    p('7. Limitations, reproducibility and conclusion', 'h1')
    p('This study evaluates text-only retrieval, one domain, 100 test questions, one labeled positive per question and three training seeds. Synthetic question phrasing, incomplete relevance labels, residual near duplicates and sampling uncertainty restrict external validity. OCR and prefix truncation can remove evidence; successful retrieval of a chart page does not establish chart understanding. The qualitative audit is descriptive and requires independent adjudication before its uncertain labels can be treated as settled ground truth.')
    p('The repository contains implementation, configurations, Slurm scripts, tests, compact training/evaluation metadata, per-query rankings, reviewed annotations and this report builder. Large checkpoints remain outside the repository; exact checkpoint-based re-evaluation requires access to those saved models, or regeneration through the training commands. Source records use a code SHA-256 because the experiment ran before an initial Git commit existed. Later report and packaging changes must not be described as the original training commit.')
    p('Exact model revision: 1110a243fdf4706b3f48f1d95db1a4f5529b4d41.<br/>Training data revision: e13d3594064836f7fd69fad7e3d2b51065b335c7.<br/>Test data revision: a2f2f358463b03b84506849460ab5094a358526c.<br/>Original run source SHA-256:<br/>0037a822e9d8c98a8f7184812222d5a87bc0a4736ed2837231c489e7057bc020', 'ref')
    p('Run <i>python3 scripts/verify_release.py</i> to check released metrics and controls without downloading data or models. The README gives commands for pinned dataset preparation, validation, full training and finalization. Image-level audit reproduction requires reacquiring the pinned source pages; their IDs and decisions are preserved without redistributing the full page corpus.')
    p('<b>Conclusion.</b> Hard-negative training did not deliver a demonstrated Recall@5 gain over standard training under the tested protocol. Standard achieved the highest mean Recall@5, while hard and random had slightly higher mean MRR. The result supports retaining a strong simple baseline and testing extraction, page chunks and relevance quality before assuming that harder negatives will help. Future work should independently adjudicate uncertain negatives and evaluate those changes through new controlled runs, not revise the frozen primary test result.')
    p('References', 'h1')
    refs = [
        ('[1] M. Faysse et al. ColPali: Efficient Document Retrieval with Vision Language Models. ICLR 2025; arXiv:2407.01449.', 'https://arxiv.org/abs/2407.01449'),
        ('[2] ViDoRe. ColPali training dataset, synthetic energy subset. Dataset card and pinned revision above.', 'https://huggingface.co/datasets/vidore/colpali_train_set'),
        ('[3] ViDoRe. syntheticDocQA_energy_test. Dataset card; MIT license.', 'https://huggingface.co/datasets/vidore/syntheticDocQA_energy_test'),
        ('[4] Sentence Transformers. all-MiniLM-L6-v2 model card.', 'https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2'),
        ('[5] Sentence Transformers. MultipleNegativesRankingLoss documentation. The project uses a custom masked loss.', 'https://www.sbert.net/docs/package_reference/sentence_transformer/losses.html#multiplenegativesrankingloss'),
    ]
    for title, url in refs:
        p(f'{title}<br/><link href="{escape(url)}" color="#285E87">{escape(url)}</link>', 'ref')

    out = ROOT / 'output/pdf/visionrag_final_report.pdf'
    out.parent.mkdir(parents=True, exist_ok=True)
    def footer(canvas, doc):
        canvas.setFont('Arial', 8); canvas.setFillColor(GRAY)
        canvas.drawString(54, 31, 'VisionRAG | Dung Ho | Final project report')
        canvas.drawRightString(558, 31, str(doc.page))
    doc = SimpleDocTemplate(str(out), pagesize=(612,792), rightMargin=72, leftMargin=72, topMargin=43, bottomMargin=52,
                            title='VisionRAG: Do Hard Negatives Help Retrieve Document Pages?', author='Dung Ho')
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(out)


if __name__ == '__main__':
    main()

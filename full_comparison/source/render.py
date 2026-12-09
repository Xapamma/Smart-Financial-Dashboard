"""Export the saved result table and attribution into PDFs and scientific charts."""
import argparse,html,re,shutil,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont,FontProperties
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4,landscape
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
from pypdf import PdfReader

METHODS=['tfidf_knn','embedding_knn','random_forest','neural_network','sgd_logistic']
NAMES=['TF-IDF KNN','Embedding KNN','Random forest','Neural network','SGD logistic regression']
SHORT=['TF-IDF\nKNN','Embedding\nKNN','Random\nforest','Neural\nnetwork','SGD\nlogistic']
EVALS=['description_grouped','merchant_grouped','chronological','moneydata']
TITLES=['Held-out descriptions: 998 rows, 13 classes','Held-out merchant families: 998 rows, 13 classes',
        'Later dates: 202 rows, 12 classes','External MoneyData: 4,046 rows, 8 classes']
def font_setup():
    for name,prop in [('DV',FontProperties(family='DejaVu Sans')),('DV-Bold',FontProperties(family='DejaVu Sans',weight='bold')),
                      ('DV-Italic',FontProperties(family='DejaVu Sans',style='italic'))]:pdfmetrics.registerFont(TTFont(name,findfont(prop)))
    pdfmetrics.registerFontFamily('DV',normal='DV',bold='DV-Bold',italic='DV-Italic',boldItalic='DV-Bold')
def inline(text):
    text=html.escape(text).replace('\u2011','-')
    text=re.sub(r'\[([^\]]+)\]\((https?://[^)]+)\)',r'<link href="\2" color="#176b9e">\1</link>',text)
    text=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',text)
    text=re.sub(r'(?<!\*)\*([^*]+)\*(?!\*)',r'<i>\1</i>',text)
    return re.sub(r'`([^`]+)`',r'\1',text)
def styles():
    s=getSampleStyleSheet()
    for name in ['Normal','BodyText','Title','Heading1','Heading2']:
        s[name].fontName='DV-Bold' if name in ['Title','Heading1','Heading2'] else 'DV'
    s['BodyText'].fontSize=9;s['BodyText'].leading=13;s['BodyText'].spaceAfter=8
    s['Title'].fontSize=20;s['Title'].leading=25;s['Title'].spaceAfter=12
    s['Heading1'].fontSize=13;s['Heading1'].leading=17;s['Heading1'].spaceBefore=12;s['Heading1'].spaceAfter=8
    s.add(ParagraphStyle('Cell',fontName='DV',fontSize=7.5,leading=10))
    s.add(ParagraphStyle('Small',fontName='DV',fontSize=7.5,leading=11,spaceAfter=8,textColor=colors.HexColor('#43505a')))
    s.add(ParagraphStyle('HeadCell',fontName='DV-Bold',fontSize=7.5,leading=10,textColor=colors.white))
    return s
def draw_chart(ax,s,e,title):
    data=s[s.evaluation.eq(e)].set_index('method');x=np.arange(5)
    a=ax.bar(x-.18,[data.loc[m,'accuracy'] for m in METHODS],.34,color='#94bed0',label='Accuracy')
    b=ax.bar(x+.18,[data.loc[m,'macro_f1'] for m in METHODS],.34,color='#244b64',label='Macro F1')
    ax.bar_label(a,fmt='%.2f',padding=3,fontsize=8);ax.bar_label(b,fmt='%.2f',padding=3,fontsize=8)
    ax.set_xticks(x,SHORT,fontsize=9);ax.set_ylim(0,1);ax.set_ylabel('Score');ax.set_title(title,fontsize=11,fontweight='bold')
    ax.legend(loc='upper left',ncol=2,frameon=False,fontsize=8);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    ax.spines['right'].set_visible(False);ax.spines['top'].set_visible(False)
def footer(canvas,doc):
    canvas.saveState();canvas.setFont('DV',7);canvas.setFillColor(colors.HexColor('#586570'))
    canvas.drawString(40,20,'Financial dashboard business | Benchmark Dec 8, 2026 | Files restored Dec 9, 2026')
    canvas.drawRightString(doc.pagesize[0]-40,20,str(doc.page));canvas.restoreState()
def markdown_pdf(text,path,s,out):
    story=[Paragraph('Full ML comparison on combined data',s['Title']),Paragraph('Benchmark: December 8, 2026. Export restored: December 9, 2026.',s['Small'])]
    blocks=text.split('\n\n');chart_added=False
    for block in blocks:
        if block.startswith('|'):
            rows=[]
            for line in block.splitlines():
                cells=[c.strip() for c in line.strip('|').split('|')]
                if all(re.fullmatch(r'[:\- ]+',c) for c in cells):continue
                rows.append(cells)
            n=len(rows[0]);width=515;fractions=([.25]+[.75/(n-1)]*(n-1)) if n==5 else ([1/n]*n)
            data=[[Paragraph(inline(c),s['HeadCell'] if i==0 else s['Cell']) for c in row] for i,row in enumerate(rows)]
            t=Table(data,colWidths=[width*f for f in fractions],repeatRows=1)
            t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#193b50')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#edf3f6'),colors.white]),
                ('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5)]))
            story.extend([t,Spacer(1,10)]);continue
        if block.startswith('# '):
            if block.startswith('# Material') and not chart_added:
                story.append(PageBreak())
                for i,e in enumerate(EVALS):
                    story.append(Image(str(out/f'chart_{e}.png'),width=510,height=240))
                    story.append(Spacer(1,12))
                    if i in [1,3]:story.append(PageBreak())
                chart_added=True
            story.append(Paragraph(inline(block[2:]),s['Heading1']))
        else:story.append(Paragraph(inline(block.replace('\n',' ')),s['BodyText']))
    doc=SimpleDocTemplate(str(path),pagesize=A4,leftMargin=40,rightMargin=40,topMargin=35,bottomMargin=35,
                          title='Full combined-data ML comparison',author='Financial dashboard business project')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
def executive(path,s,data):
    def p(t,style='BodyText'):return Paragraph(t,s[style])
    width=landscape(A4)[0]-80
    rows=[[p(c,'HeadCell') for c in ['ML method','Held-out descriptions','Held-out merchants','Later dates','External MoneyData']]]
    for m,n in zip(METHODS,NAMES):
        row=[p(n,'Cell')]
        for e in EVALS:
            r=data[data.method.eq(m)&data.evaluation.eq(e)].iloc[0];value=f'{r.accuracy:.1%} / {r.macro_f1:.3f}'
            if m=='sgd_logistic':value='<b>'+value+'</b>'
            row.append(p(value,'Cell'))
        rows.append(row)
    t=Table(rows,colWidths=[width*.24]+[width*.19]*4)
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#193b50')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#edf3f6'),colors.white]),
        ('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),11),('BOTTOMPADDING',(0,0),(-1,-1),11)]))
    story=[p('Full comparison of five ML methods','Title'),p('Benchmark December 8, 2026 | Downloads restored December 9, 2026','Small'),
       p('<b>SGD logistic regression led all four tests in the combined-data comparison.</b> All methods used the same personal history, 64,000 mapped existing synthetic rows, and the fixed 30,000-row cleaned Mitul sample, with test-specific source exclusions.'),t,Spacer(1,10),
       p('Cells show <b>accuracy / macro F1</b>. Description and merchant tests: 998 rows / 13 classes; later dates: 202 / 12; MoneyData: 4,046 / 8. Compare methods within each test.','Small'),
       p('<b>Testing:</b> 60 selected fits and 180 training-only configuration scores. Shared outer splits and source weights; one inner holdout chooses among three settings for each method. MoneyData stays outside training and tuning. Personal-history overrides are separate from this raw-ML table.'),
       p('<b>Material failures:</b> All five methods have zero external F1 for Savings &amp; Investments (151 rows). The leading SGD method also has zero F1 for Health &amp; Wellness (27 rows).'),
       p('<b>Limits:</b> MoneyData covers only 61.6% of its supplied rows and represents one previously examined UK account history. Category mapping, repeated transactions, rare classes, and bounded search budgets limit generalization. The earlier 74.7% personal accuracy used the existing synthetic source with personal history, a different recipe.'),
       p('<b>Credits:</b> MoneyData: Robert Laramee (2026), Mendeley Data V1, <link href="https://doi.org/10.17632/dnxtg6n4rv.1" color="#176b9e">doi:10.17632/dnxtg6n4rv.1</link>, CC BY 4.0. MoneyVis: Firat, Vytla, Singh, Jiang, and Laramee (2023), <link href="https://doi.org/10.2312/evs.20231052" color="#176b9e">doi:10.2312/evs.20231052</link>. Synthetic data: DoDataThings v2 and Mitul Shah (each listed as MIT). Frozen embeddings: Sentence Transformers all-MiniLM-L6-v2 (listed as Apache 2.0), with research credits to Reimers and Gurevych; Wang and colleagues. Personal labels: Savanna McLelland. Our changes include mapping, holdout filtering, and Mitul deduplication/USA sampling. Full links, adaptations, model revision, software and font credits accompany the detailed report.','Small')]
    SimpleDocTemplate(str(path),pagesize=landscape(A4),leftMargin=40,rightMargin=40,topMargin=30,bottomMargin=30,
                       title='ML comparison executive summary',author='Financial dashboard business project').build(story,onFirstPage=footer,onLaterPages=footer)
def main(root):
    out=root/'output';font_setup();s=styles()
    full=out/'full_comparison_scores.csv'
    if full.exists():data=pd.read_csv(full).query("component == 'ml' and method != 'training_majority'")
    else:
        data=pd.read_csv(out/'reference_report_scores.csv');data['accuracy']=data.accuracy_percent/100
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    for e,title in zip(EVALS,TITLES):
        fig,ax=plt.subplots(figsize=(7.1,3.35));draw_chart(ax,data,e,title);fig.tight_layout();fig.savefig(out/f'chart_{e}.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(14,9.5))
    for ax,e,title in zip(axs.ravel(),EVALS,TITLES):draw_chart(ax,data,e,title)
    fig.suptitle('Five ML methods trained on the same combined data',fontsize=17,fontweight='bold')
    fig.text(.06,.015,'Sources: Savanna McLelland; DoDataThings v2; Mitul Shah; MoneyData / MoneyVis (Laramee; Firat et al.).\nFrozen MiniLM: Sentence Transformers community. Values follow the saved benchmark; test sets have different class coverage.',fontsize=9)
    fig.subplots_adjust(top=.9,bottom=.14,hspace=.45,wspace=.25)
    fig.savefig(out/'full_ml_comparison.png',dpi=180,bbox_inches='tight');fig.savefig(out/'full_ml_comparison.svg',bbox_inches='tight');plt.close(fig)
    text=(out/'recovered_dec8_report.md').read_text()
    (out/'full_ml_comparison_report.md').write_text(text)
    markdown_pdf(text,out/'full_ml_comparison_report.pdf',s,out)
    executive(out/'full_ml_comparison_executive_summary.pdf',s,data)
    assert len(PdfReader(out/'full_ml_comparison_executive_summary.pdf').pages)==1
    print('Reports and charts exported. Full PDF pages:',len(PdfReader(out/'full_ml_comparison_report.pdf').pages))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);main(p.parse_args().root)

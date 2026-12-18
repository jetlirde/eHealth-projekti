"""Rebuild Albanian tables and the vector figure from aggregate inputs only."""
import csv
from collections import Counter
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / 'ml/results/thesis_phase5'
METRICS = ['ROC-AUC', 'Precizioni mesatar (AP)', 'Saktësia', 'Precizioni', 'Ndjeshmëria', 'F1', 'Rezultati Brier']
LABELS = ['Platforma · 26', 'Eksperimental · 27', 'I plotë · 30', '30 − 26', '27 − 26']
MODELS = ['26', '27', '30', '30-26', '27-26']
# Semantic review of observed displays. No numeric conversion or production remapping.
MAP = {
    '01': ('1', 'Përputhje sipas kategorisë', 'Shtëpi ose vetëkujdes. Pa dëshmi për shërbim në shtëpi.'),
    '1': ('1', 'Përafrim', 'Variant pa zero. Interpretimi mbështetet te teksti për shtëpinë.'),
    '02': ('2', 'Përputhje sipas kategorisë', 'Transferim në një spital tjetër afatshkurtër.'),
    '04': ('4?', 'E pasigurt', 'Kujdes mbështetës. Nuk dëshmon institucion ICF. Pa rikodim.'),
    '41': ('20?', 'Përafrim, përjashtim', 'Vdekje në institucion. Kushtet Medicaid dhe hospice nuk verifikohen.'),
    '50': ('13', 'Përputhje, përjashtim', 'Hospice në shtëpi.'),
}


def table(title, header, rows):
    data = [header, ['---']*len(header), *rows]
    return '## ' + title + '\n\n' + '\n'.join('| ' + ' | '.join(map(str, row)) + ' |' for row in data) + '\n'


def csv_out(name, header, rows):
    with (OUT/name).open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def figure(auc):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none',
                         'svg.hashsalt':'phase5'})
    fig = plt.figure(figsize=(9,5.7), facecolor='white')
    ink = '#102E43'
    fig.text(.03,.94,'Rishtrimi brenda 30 ditëve', size=17, color=ink, weight='bold')
    fig.text(.03,.886,'Testimi i brendshëm në UCI   /   19 845 shtrime   /   13 996 pacientë', color='#435D6A')
    for top, height, ids, title, limits, ticks in [
            (.79,.30,[0,1,2],'A    ROC-AUC',(.625,.7),[.63,.65,.67,.69]),
            (.375,.21,[3,4],'B    Diferenca e çiftuar në ROC-AUC',(-.002,.043),[0,.01,.02,.03,.04])]:
        ax = fig.add_axes([.278,top-height,.39,height])
        ax.set_xlim(limits)
        ax.set_xticks(ticks, [f'{x:.2f}' for x in ticks])
        ax.set_ylim(-.5,len(ids)-.5)
        ax.tick_params(length=0, colors=ink, pad=7)
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis='x', color='#DCE6EB', lw=.8)
        if 3 in ids:
            ax.axvline(0, color='#637980', ls='--', lw=1)
        fig.text(.03,top+.014,title, weight='bold', color=ink)
        fig.text(.701,top+.014,'Vlera  [IB 95%]', color=ink, weight='bold')
        for j,i in enumerate(ids):
            y = len(ids)-1-j
            e,l,u = (auc[MODELS[i]][k] for k in ('estimate','lower','upper'))
            color = ['#496582','#00756B','#A14519','#A14519','#00756B'][i]
            ax.errorbar(e,y,xerr=[[e-l],[u-e]],color=color, capsize=4, lw=2, marker='o',ms=7)
            trans = ax.get_yaxis_transform()
            ax.text(-.635,y,LABELS[i],transform=trans,va='center',color=ink)
            ax.text(1.085,y,f'{e:.4f}  [{l:.4f}, {u:.4f}]',transform=trans,va='center',color=ink)
    fig.text(.03,.04,'IB 95% me metodën e percentileve nga 5 000 rimostrime të pacientëve me zëvendësim.',
             color='#435D6A', size=9)
    for ext, meta in [('pdf',{'CreationDate':None}), ('svg',{'Date':None}), ('png',{})]:
        fig.savefig(OUT / ('auc_sq.'+ext),dpi=350,metadata=meta)
    plt.close(fig)


def main():
    u = json.loads((OUT/'uci.json').read_bytes())
    rows = {k:[v for v in u['intervals'] if v['model']==k] for k in MODELS}
    figure({k:r[0] for k,r in rows.items()})
    blocks = ['# Faza 5 · Testimi i brendshëm dhe mbulimi në FHIR\n']
    header = ['Modeli'] + METRICS
    data = [[name]+[f"{v['estimate']:.6f}" for v in rows[k]] for name,k in zip(LABELS,MODELS)]
    csv_out('metrics_sq.csv',header,data)
    blocks.append(table('1. Performanca në të njëjtin grup testimi',header,data[:3]))
    blocks.append(table('2. Matricat e konfuzionit në pragun 0,50',
        ['Veçori','Negativë të vërtetë','Pozitivë të rremë','Negativë të rremë','Pozitivë të vërtetë'],
        [[v[k] for k in ['model','tn','fp','fn','tp']] for v in u['confusion']]))
    for title, subset in [('3. ROC-AUC dhe intervalet e besimit',[(name,rows[k][0]) for name,k in zip(LABELS,MODELS)]),
                          ('4. Dallimet e çiftuara për 27 kundrejt 26 veçorive',zip(METRICS,rows['27-26']))]:
        blocks.append(table(title,['Treguesi','Vlera','Kufiri i poshtëm (95%)','Kufiri i sipërm (95%)'],
            [[name]+[f'{r[k]:.6f}' for k in ('estimate','lower','upper')] for name,r in subset]))
    blocks.append('Rimostrimi ruajti të gjitha shtrimet e secilit pacient. Për Brier, vlerat më të ulëta janë më të mira.\n')
    fhir = json.loads((OUT/'fhir.json').read_bytes())
    selected = [r for r in fhir['fhir_coverage'] if r['scope']=='eligible_terminal']
    blocks.append(table('5. Disponueshmëria në eksport për episodet e pranueshme',
        ['Burimi','Episode','Me kod','Pa kod','Mbulimi (%)'],
        [[r['dataset'],r['n'],r['coded'],r['uncoded'],f"{r['percent']:.3f}" if r['n'] else '—'] for r in selected]))
    counts = Counter()
    for r in fhir['fhir_codes']:
        if r['system'] != 'http://www.nubc.org/patient-discharge' or r['code'] not in MAP:
            raise ValueError('Review new codes')
        if r['dataset']=='main_total':
            counts[r['scope'],r['code']] += r['n']
    header = ['Kodi FHIR','Të gjitha vizitat','Daljet e pranueshme','ID në UCI','Lidhja','Shënime']
    mapping = [[code,counts['all',code],counts['eligible_terminal',code],*spec] for code,spec in MAP.items()]
    csv_out('mapping_sq.csv',header,mapping)
    blocks.append(table('6. Krahasimi semantik i kodeve në pesë grupet kryesore',header,mapping))
    components = {r['dataset']:r for r in fhir['fhir_coverage'] if r['scope']=='eligible_components'}
    times = {r['dataset']:r for r in json.loads((OUT/'provenance.json').read_bytes())
             if r['scope']=='eligible_terminal'}
    timing = []
    for r in selected:
        name = r['dataset']
        c, t = components[name], times[name]
        if r['coded'] != t['coded'] or r['coded'] != sum(t[k] for k in ('by_end','after_end','unknown')):
            raise ValueError('Check provenance denominators')
        timing.append([name,c['n'],c['coded'],f"{c['percent']:.3f}" if c['n'] else '—',r['coded'],
                       t['by_end'],t['after_end'],t['unknown']])
    blocks.append(table('7. Shtrimet përbërëse dhe koha e regjistrimit të Provenance për daljet me kod',
        ['Burimi','Shtrime','Me kod','Mbulimi (%)','Dalje me kod','Deri në dalje','Pas daljes','Pa kohë'],timing))
    blocks.append('Vetëm main_total bashkon grupet 42–46. Prania në eksport nuk provon se kodi ishte regjistruar në çastin e daljes.\n')
    (OUT/'tables_sq.md').write_text('\n'.join(blocks), encoding='utf-8')


if __name__ == '__main__':
    main()

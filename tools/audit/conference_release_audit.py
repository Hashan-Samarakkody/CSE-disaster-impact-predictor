"""CONFERENCE RELEASE AUDIT — Prof. Z. Rachev, 28 December 2026.

Supplied with the SCSE 2027 paper review and committed UNCHANGED (RC-03). Catches
stale reported values, verifies A4 and page count, flags font/metadata problems and
detects the known mixed-sample Table III issue. It cannot inspect missing raw
artifacts or replace visual inspection of figures.

Requires Python 3.10+ and PyMuPDF. Do not install dependencies into the frozen
research environment.

Run:
  python conference_release_audit.py SCSE2027_Paper.pdf
  python conference_release_audit.py revised_paper.pdf --thesis regenerated_thesis.pdf
  python conference_release_audit.py --self-test
"""
import argparse
import re
import fitz

EXPECTED = {
    'return reference p': '.717',
    'turnover reference p': '.719',
    'best concordance': '0.658',
    'direction adjusted reference p': '.010',
}


def norm(t):
    return re.sub(r'\s+', ' ', t.replace('\u2212', '-'))


def rank_reference(obs, samples):
    """Centered rank reference; ties count in both tails."""
    B = len(samples)
    if B == 0:
        raise ValueError('No reference samples')
    return min(1., 2 * min(1 + sum(v >= obs for v in samples),
                           1 + sum(v <= obs for v in samples)) / (B + 1))


def holm(raw):
    if not raw or any(not 0 <= p <= 1 for p in raw):
        raise ValueError('Invalid p-values')
    out = [0.] * len(raw)
    running = 0
    for j, i in enumerate(sorted(range(len(raw)), key=raw.__getitem__)):
        running = max(running, (len(raw) - j) * raw[i])
        out[i] = min(1., running)
    return out


def audit(pdf, thesis=None):
    notes = []
    with fitz.open(pdf) as doc:
        if not 4 <= len(doc) <= 6:
            notes.append('Must be 4-6 pages')
        fonts = set()
        for page in doc:
            w, h = page.rect.width, page.rect.height
            if abs(w - 595.28) > 2 or abs(h - 841.89) > 2:
                notes.append('Non-A4 page: ' + str(page.number + 1))
            fonts.update(f[3] for f in page.get_fonts())
        if not any('TimesNewRoman' in f.replace(' ', '') for f in fonts):
            notes.append('Times New Roman not detected; inspect template/font')
        print('Embedded fonts:', sorted(fonts))
        if (doc.metadata or {}).get('author', '').strip():
            notes.append('Remove author metadata for blind review')
        pages = [norm(p.get_text(sort=True)) for p in doc]
    text = ' '.join(pages)
    for key, value in EXPECTED.items():
        if value not in text:
            notes.append(f'Missing candidate {key}: {value}')
    if 'XXX-X-XXXX-XXXX-X' in text:
        notes.append('Generic IEEE copyright placeholder: verify instructions')
    # The old Table III row places n=66, +0.630 and .719 together.
    # Extraction order may vary; flag for human inspection, never auto-rewrite.
    for i, p in enumerate(pages):
        if 'TABLE III' in p.upper() and ('0.630' in p or '+.630' in p):
            if '.719' in p and ('66' in p and '61' in p):
                notes.append(f'Page {i+1}: check distinct 66-event descriptive '
                             'and 61-event matched-reference rows in Table III/Fig. 1')
    for phrase in ['when every onset is known', 'resolves the disagreement']:
        if phrase in text.lower():
            notes.append('Overclaim: ' + phrase)
    # Check all candidate numbers in final thesis abstract and paper.
    if thesis:
        with fitz.open(thesis) as d:
            ap = next((norm(p.get_text(sort=True)) for p in d
                       if 'Abstract' in p.get_text() and
                       'matched-date' in p.get_text().lower()), '')
        for key, value in EXPECTED.items():
            if value not in ap:
                notes.append(f'Thesis abstract missing candidate {key}: {value}')
    # Reference Monte Carlo arithmetic in response.
    p = 5 / 5001
    print('Four exceedances / 5,000: raw reference p =', p,
          '; adjusted for ten if smallest =', min(1, 10 * p))
    print('Do not infer formal validity from these calculations.')
    for note in notes:
        print('CHECK:', note)
    if not notes:
        print('No heuristic flags; verify every table and figure manually.')
    return notes


def self_test():
    assert rank_reference(10, [1, 2, 3, 4]) == .4
    assert rank_reference(2, [1, 2, 2, 3]) == 1.
    assert holm([.001, .02, .04]) == [.003, .04, .04]
    assert round(5 / 5001, 4) == .001
    print('Synthetic reference-rank and Holm checks passed.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('pdf', nargs='?')
    p.add_argument('--thesis')
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args()
    if a.self_test:
        self_test()
    if a.pdf:
        audit(a.pdf, a.thesis)
    if not (a.pdf or a.self_test):
        p.error('Provide PDF or --self-test')

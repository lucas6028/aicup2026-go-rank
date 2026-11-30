import json, csv
K = json.load(open('knn.json')); L = json.load(open('localnb.json')); P = json.load(open('pairs.json')); U = json.load(open('unseen.json'))
DASH = '–'


def w(name, cols, rows):
    with open(f'dash/{name}.csv', 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f); wr.writerow(cols); wr.writerows(rows)
    print(name); print('  ', cols)
    for r in rows:
        print('  ', r)


# harvest per the same size bins (merge 5-10 and 10-20)
h = {(d['lo'], d['hi']): d for d in P['harvest']}
hm = {(5, 20): dict(players=h[(5, 10)]['players'] + h[(10, 20)]['players'], own=h[(5, 10)]['own'] + h[(10, 20)]['own'], found=h[(5, 10)]['found'] + h[(10, 20)]['found'])}
for k in [(20, 40), (40, 80), (80, 160), (160, 400), (400, 5000)]:
    hm[k] = h[k]
tot_own = sum(v['own'] for v in hm.values())
rows = []
for i, d in enumerate(K['by_size']):
    k = (d['lo'], d['hi'])
    lab = f"{d['lo']}{DASH}{d['hi'] - 1}" if d['hi'] < 5000 else '400+'
    v = hm[k]
    rows.append([i + 1, lab, v['players'], round(v['own'] / tot_own * 100, 1), d['n'], round(d['encoder'] * 100, 1), round(d['base'] * 100, 1), round(d['cover'] * 100, 1),
                 v['found'], round(v['found'] / v['own'] * 100, 1)])
w('recognition_by_games', ['order', 'player_games', 'players', 'share_of_games_pct', 'test_games', 'encoder_top1_pct', 'encoder_nb_top1_pct', 'in_top50_pct',
                           'opponent_sides_found', 'found_per_100_own_games'], rows)

kr = {(r['base'], r['add']): r for r in K['results']}
lr = {(r['base'], r['add']): r for r in L['results']}
base = kr[('encoder+NB', 'none')]['top1_B']
kbest = max((r for r in K['results'] if r['base'] == 'encoder+NB' and r['add'] != 'none'), key=lambda r: r['top1_A'])
rows = [
    [1, 'Nearest training games of each candidate', 'Top-1 on held-out games, clean half', round(base * 100, 2), round((base + K['gain_B']) * 100, 2), round(K['gain_B'] * 100, 2), round(K['gain_B_se'] * 100, 2), 'No gain'],
    [2, 'Whole-game reply-pattern profile', 'Top-1 on held-out games, clean half', round(L['base_B'] * 100, 2), round(L['plus_B'] * 100, 2), round(L['gain_B'] * 100, 2), round(L['gain_B_se'] * 100, 2), 'No gain'],
]
w('recognition_tests', ['order', 'idea', 'measure', 'without_pct', 'with_pct', 'change_points', 'standard_error_points', 'verdict'], rows)

rows = [[i + 1, n, int(U[n][0]), U['candidates'], round(U[n][1] * 100, 1), round(U[n][2] * 100, 1)] for i, n in enumerate(['5', '10', '20'])]
w('unseen_players', ['order', 'query_games', 'queries', 'candidates', 'top1_pct', 'top5_pct'], rows)

rows = [[i + 1, f'{t}+', round(P['pair_share'][t][0] * 100, 1), round(P['pair_share'][t][1] * 100, 1), P['pair_share'][t][2]] for i, t in enumerate(['2', '3', '5', '10', '20'])]
w('pair_recurrence', ['order', 'pair_games', 'games_pct', 'chance_pct', 'pairs'], rows)

mb = P['margin_bins']
top = [b for b in mb if b['q_lo'] >= 0.9]
ntop = sum(b['n'] for b in top)
allr = K['results']
w('recognition_summary', ['held_out_games', 'encoder_top1_pct', 'encoder_nb_top1_pct', 'in_top50_pct', 'nearest_game_alone_top1_pct',
                          'median_share_most_frequent_opponent_pct', 'median_share_top3_opponents_pct', 'top_decile_repeat_pct', 'top_decile_repeat_chance_pct',
                          'harvest_sides', 'harvest_pct_of_games'],
  [[K['queries'], round((kr[('encoder', 'none')]['top1_A'] * K['half_A'] + kr[('encoder', 'none')]['top1_B'] * K['half_B']) / K['queries'] * 100, 1),
    round((kr[('encoder+NB', 'none')]['top1_A'] * K['half_A'] + kr[('encoder+NB', 'none')]['top1_B'] * K['half_B']) / K['queries'] * 100, 1),
    round(K['cover50'] * 100, 1), round(K['knn_alone_top1'] * 100, 1),
    round(P['owner_top1_share'][2] * 100, 1), round(P['owner_top3_share'][2] * 100, 1),
    round(sum(b['same'] * b['n'] for b in top) / ntop * 100, 1), round(sum(b['same_null'] * b['n'] for b in top) / ntop * 100, 1),
    sum(v['found'] for v in hm.values()), round(sum(v['found'] for v in hm.values()) / tot_own * 100, 1)]])

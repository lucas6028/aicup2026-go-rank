import json, csv
S = json.load(open('eda_stats.json')); S2 = json.load(open('eda_stats2.json'))
DASH = '–'


def w(name, cols, rows):
    with open(f'dash/{name}.csv', 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f); wr.writerow(cols); wr.writerows(rows)
    print(name, len(rows), 'rows'); print('  ', cols)
    for r in rows[:14]:
        print('  ', r)


o = S['overview']; pa = S['players_all']; t = S['test']; sh = S2['shift']
hd = pa['hd_counts']; hd2p = sum(v for k, v in hd.items() if int(k) >= 2)
pv = max(abs(v['z']) for k, v in S['pub_vs_priv'].items() if k != 'n')
w('overview', ['train_games', 'train_players', 'levels', 'train_moves_millions', 'train_strict_format', 'train_duplicate_games', 'players_in_two_levels',
               'gpp_median', 'gpp_max', 'players_under_5_games', 'players_1000_plus', 'top10_players_games_pct', 'top1pct_players_games_pct', 'effective_players',
               'hd2plus_games', 'hd2plus_pct', 'hd_le1_games', 'player_colour_units',
               'test_questions', 'test_games', 'test_strict_format', 'test_duplicate_games', 'test_games_in_train', 'test_mixed_colour_questions', 'test_hd2plus_games',
               'test_white_games_pct', 'train_max_moves', 'test_max_moves', 'train_games_longer_than_test_max', 'pubpriv_max_abs_z'],
  [[o['train_games'], o['train_players'], 10, round(o['train_moves_total'] / 1e6, 1), o['train_ok'], o['train_dup_games'], o['players_multi_level'],
    int(pa['gpp'][3]), int(pa['gpp'][7]), pa['lt5'], pa['ge1000'], round(pa['top10_share'] * 100, 1), round(pa['top1pct_share'] * 100, 1), round(pa['eff_players']),
    hd2p, round(hd2p / o['train_games'] * 100, 1), S['signals']['n_games'], S2['units'],
    o['test_questions'], o['test_games'], o['test_ok'], o['test_dup_inside'], o['test_in_train'], t['all']['q_mixed'], sum(v for k, v in t['all']['hd'].items() if int(k) >= 2),
    round(t['all']['w_share_games'] * 100, 1), int(S['length']['train_q'][6]), int(S['length']['test_q'][6]), S['length']['train_gt_test_max'], round(pv, 1)]])

rows = []
kyu = {'D': f'10{DASH}12 kyu', 'C': f'7{DASH}9 kyu', 'B': f'4{DASH}6 kyu', 'A': f'1{DASH}3 kyu'}
for i, p in enumerate(S['per_level']):
    ph = S['phase_line']['by_level'][i]
    med = p['gpp']['median']
    rows.append([p['level'], i + 1, kyu.get(p['level'], p['level'][0] + ' dan'), p['players'], round(p['eff_players']),
                 int(med) if med == int(med) else med, round(p['gpp']['mean'], 1), p['gpp']['max'],
                 round(p['top10_share'] * 100, 1), S2['units_by_level'][i], int(p['len_q'][1]), int(p['len_q'][3]), int(p['len_q'][5]),
                 round(p['hd'][0] * 100, 1), round(p['hd'][1] * 100, 1), round(sum(p['hd'][2:]) * 100, 1), round(p['hd1_black'] * 100, 1), round(p['hd2p_black'] * 100, 1),
                 round(sh['n_moves']['level_means'][i], 1), round(sh['own_line1']['level_means'][i] * 100, 2), round(sh['opp_line1']['level_means'][i] * 100, 2),
                 round(sh['own_dist']['level_means'][i], 3), round(sh['opp_dist']['level_means'][i], 3), round(sh['own_far']['level_means'][i] * 100, 2),
                 round(sh['early33']['level_means'][i] * 100, 1), round(sh['last_mover']['level_means'][i] * 100, 1), round(sh['hd1']['level_means'][i] * 100, 1),
                 round(ph[0][0] * 100, 2), round(ph[1][0] * 100, 2), round(ph[2][0] * 100, 2),
                 round(sh['fk44']['level_means'][i] * 100, 1), round(sh['fk34']['level_means'][i] * 100, 1)])
w('levels', ['level', 'order', 'strength', 'players', 'effective_players', 'games_per_player_median', 'games_per_player_mean', 'games_per_player_max', 'top10_players_games_pct', 'player_colour_units',
             'moves_p10', 'moves_median', 'moves_p90', 'hd0_pct', 'hd1_pct', 'hd2plus_pct', 'hd1_black_pct', 'hd2plus_black_pct',
             'moves_mean', 'own_first_line_pct', 'opp_first_line_pct', 'own_distance', 'opp_distance', 'own_far_pct', 'early33_pct', 'last_move_pct', 'hd1_question_pct',
             'first_line_open_pct', 'first_line_middle_pct', 'first_line_late_pct', 'first_move_44_pct', 'first_move_34_pct'], rows)

feat = [('n_moves', 'Game length', 'moves', 1, 1), ('own_line1', 'Own moves on the first line', '%', 100, 2), ('own_line2', 'Own moves on the second line', '%', 100, 2),
        ('own_dist', 'Own distance to the previous move', 'points', 1, 3), ('own_far', 'Own moves 5+ points away', '%', 100, 2),
        ('opp_line1', 'Opponent moves on the first line', '%', 100, 2), ('opp_dist', 'Opponent distance to the previous move', 'points', 1, 3),
        ('last_mover', 'Player made the last move', '%', 100, 1), ('early33', 'Player took a 3-3 point in the first 40 moves', '%', 100, 1),
        ('hd1', 'Games tagged HD[1]', '%', 100, 1), ('fk44', 'First own move on a 4-4 point', '%', 100, 1), ('fk34', 'First own move on a 3-4 point', '%', 100, 1),
        ('fk33', 'First own move on a 3-3 point', '%', 100, 2)]
rows = []
for k, lab, unit, m, dp in feat:
    v = sh[k]
    rows.append([k, lab, unit, round(v['test'] * m, dp), round(v['se'] * m, max(dp, 2)), round(v['bal'] * m, dp), round(v['lo'] * m, dp), round(v['hi'] * m, dp),
                 round(v['z_bal'], 1), 'yes' if v['outside'] else 'no'])
rows.sort(key=lambda r: -abs(r[8]))
w('shift', ['feature', 'label', 'unit', 'test_mean', 'test_se', 'train_balanced', 'level_min', 'level_max', 'z', 'outside_level_range'], rows)

g = S['signals']; rows = []
for k, lab, unit, m, dp in feat[:9]:
    v = g['variance'][k]
    rows.append([k, lab, round(g['spearman_game'][k], 3), round(g['spearman_player'][k], 3), round(v['share'][0] * 100, 2), round(v['share'][1] * 100, 1), round(v['share'][2] * 100, 1),
                 round(v['eta2']['1'] * 100, 1), round(v['eta2']['5'] * 100, 1), round(v['eta2']['10'] * 100, 1), round(v['eta2']['20'] * 100, 1), round(v['eta2_inf'] * 100, 1)])
rows.sort(key=lambda r: -r[10])
w('signals', ['feature', 'label', 'spearman_game', 'spearman_player', 'var_level_pct', 'var_player_pct', 'var_game_pct', 'level_share_1_game_pct', 'level_share_5_games_pct',
              'level_share_10_games_pct', 'level_share_20_games_pct', 'level_share_limit_pct'], rows)

L = S['length']; rows = []
for i, b in enumerate(L['bins']):
    if b > 360:
        continue
    rows.append([b, f'{b}{DASH}{b + 19}', round(L['train'][i] * 100, 2), round(L['test'][i] * 100, 2), round(L['by_level'][0][i] * 100, 2), round(L['by_level'][9][i] * 100, 2)])
w('length', ['bin_start', 'moves', 'train_pct', 'test_pct', 'level_d_pct', 'level_6d_pct'], rows)

hp = [sum(p['hist_players'][j] for p in S['per_level']) for j in range(9)]
hg = [sum(p['hist_games'][j] for p in S['per_level']) for j in range(9)]
bl = [b.replace('–', DASH) for b in S['gpp_bins']]
w('games_per_player', ['order', 'games_per_player', 'players', 'players_pct', 'games_pct'],
  [[j + 1, bl[j], hp[j], round(hp[j] / sum(hp) * 100, 1), round(hg[j] / sum(hg) * 100, 1)] for j in range(9)])

rows = [[p['level'], i + 1, round(p['hd'][0] * 100, 1), round(p['hd'][1] * 100, 1), round(sum(p['hd'][2:]) * 100, 1)] for i, p in enumerate(S['per_level'])]
rows.append(['All training', 11, round(hd['0'] / 1e4, 1), round(hd['1'] / 1e4, 1), round(hd2p / 1e4, 1)])
rows.append(['Test', 12, round(t['all']['hd']['0'] / 100, 1), round(t['all']['hd']['1'] / 100, 1), 0.0])
w('handicap', ['group', 'order', 'hd0_pct', 'hd1_pct', 'hd2plus_pct'], rows)

rows = []
for sp, name in [('public', 'Public'), ('private', 'Private')]:
    d = t[sp]
    rows.append([name, d['questions'], d['num_games']['5'], d['num_games']['10'], d['num_games']['15'], d['num_games']['20'], d['games'], d['q_black'], d['q_white'], d['q_mixed'],
                 round(d['hd1_share_games'] * 100, 1), round(d['len_mean'], 1), round(d['w_share_games'] * 100, 1)])
w('test_sets', ['split', 'questions', 'questions_5_games', 'questions_10_games', 'questions_15_games', 'questions_20_games', 'games', 'black_questions', 'white_questions',
                'mixed_colour_questions', 'hd1_games_pct', 'moves_mean', 'white_games_pct'], rows)

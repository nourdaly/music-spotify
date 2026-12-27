"""Music Playlist Generator — Dynamic Programming project.
Run: python music_playlist_generator.py --help
Optional charts: pip install matplotlib
The algorithm preserves input order (optimal subsequence, not permutation).
"""
from functools import lru_cache
from time import perf_counter
import argparse
import random
import json
import unittest


def generate_playlist(songs, Tmax=60, *, exact=False, objective='popularity',
                      alpha=1, beta=5, gamma=3, artist_limit=None,
                      mood=False, preferred_genres=(), genre_bonus=5,
                      min_songs=0, duration_penalty=0):
    """Return (optimal score, list of indices); (None, []) if infeasible."""
    if not isinstance(Tmax, int) or Tmax < 0 or min_songs < 0:
        raise ValueError('Invalid time or minimum song count')
    if artist_limit is not None and artist_limit < 1:
        raise ValueError('Artist limit must be positive')
    if objective not in ('popularity', 'weighted', 'smoothness', 'diversity', 'combined'):
        raise ValueError('Unknown objective')
    songs = tuple(songs)
    n = len(songs)
    ids = [s.get('id', i) for i, s in enumerate(songs)]
    if len(set(ids)) != n:
        raise ValueError('Duplicate song IDs')
    for s in songs:
        if not isinstance(s['duration'], int) or s['duration'] <= 0:
            raise ValueError('Durations must be positive integer minutes')
        if not 0 <= s['energy'] <= 10 or not 0 <= s['popularity'] <= 100 or not s['genre']:
            raise ValueError('Invalid song energy, popularity or genre')
        if artist_limit is not None and not s.get('artist'):
            raise ValueError('Artist required when artist constraint is enabled')
    artists = sorted({s['artist'] for s in songs}) if artist_limit is not None else []
    artist_index = {a: i for i, a in enumerate(artists)}
    # For pure smoothness, require a nontrivial playlist unless specified otherwise.
    if objective == 'smoothness' and not exact:
        min_songs = max(2, min_songs)
    impossible = float('-inf')
    preferred_genres = set(preferred_genres)

    def take_transition(i, time_left, last_energy, last_genre, count, needed, counts):
        s = songs[i]
        d, e, g = s['duration'], s['energy'], s['genre']
        if d > time_left or (last_energy != -1 and abs(e-last_energy) > 2):
            return None
        new_count = count + 1 if g == last_genre else 1
        if new_count > 3:
            return None
        if mood:
            position = (Tmax-time_left)/Tmax if Tmax else 0
            if (position < .3 and e > 5) or (.3 <= position < .7 and e < 7) or (position >= .7 and e > 6):
                return None
        if artist_limit is not None:
            a = artist_index[s['artist']]
            if counts[a] >= artist_limit:
                return None
            counts = counts[:a] + (counts[a]+1,) + counts[a+1:]
        variation = abs(e-last_energy) if last_energy != -1 else 0
        smooth = 10-variation if last_energy != -1 else 0
        diversity = int(g != last_genre)  # follows report, including first song
        reward = {'popularity': s['popularity'],
                  'weighted': alpha*s['popularity']+beta*smooth+gamma*diversity,
                  'smoothness': -variation, 'diversity': diversity,
                  'combined': diversity-variation}[objective]
        reward += genre_bonus * (g in preferred_genres) - duration_penalty*d
        return reward, (i+1, time_left-d, e, g, new_count, max(0, needed-1), counts)

    @lru_cache(None)
    def dp(i, time_left, last_energy, last_genre, count, needed, counts):
        # The last two dimensions are constant for the original five-state DP.
        if i == n or time_left == 0:
            return 0 if needed == 0 and (not exact or time_left == 0) else impossible
        if n-i < needed:
            return impossible
        best = dp(i+1, time_left, last_energy, last_genre, count, needed, counts)
        transition = take_transition(i, time_left, last_energy, last_genre, count, needed, counts)
        if transition is not None:
            reward, next_state = transition
            best = max(best, reward + dp(*next_state))
        return best

    state = (0, Tmax, -1, '', 0, min_songs, (0,)*len(artists))
    score = dp(*state)
    if score == impossible:
        return None, []
    playlist = []
    while state[0] < n and state[1] > 0:
        i = state[0]
        skip_state = (i+1, *state[1:])
        transition = take_transition(*state)
        if transition is not None:
            reward, next_state = transition
            if reward + dp(*next_state) >= dp(*skip_state):
                playlist.append(i)
                state = next_state
                continue
        state = skip_state
    return score, playlist


def song(i, duration, energy, genre, popularity, artist=None):
    return dict(id=i, title=f'Song {i}', duration=duration, energy=energy,
                genre=genre, popularity=popularity, artist=artist or f'Artist {i%4}')


# Seven songs explicitly listed on slide 28; artist names are synthetic.
SONGS = [song(0,3,6,'pop',95), song(1,4,7,'rock',88),
         song(2,5,5,'jazz',70), song(3,3,8,'electronic',92),
         song(4,4,6,'pop',85), song(5,6,4,'jazz',75), song(6,5,7,'rock',90)]


def show_playlist(songs, score, indices):
    if score is None:
        print('No feasible playlist.'); return
    print(f'Optimal objective score: {score:g}')
    print('Playlist indices:', indices)
    print(f"{'ID':<8}{'Title':<22}{'Min':>5}{'Energy':>8}  {'Genre':<14}{'Popularity':>10}")
    for i in indices:
        s = songs[i]
        print(f"{str(s.get('id',i)):<8}{s.get('title',f'Song {i}'):<22}{s['duration']:>5}{s['energy']:>8}  {s['genre']:<14}{s['popularity']:>10}")
    print('Total duration:', sum(songs[i]['duration'] for i in indices), 'minutes')
    print('Total popularity:', sum(songs[i]['popularity'] for i in indices))


def benchmark(plot=False):
    rng = random.Random(42)
    data = [song(i,rng.randint(2,7),rng.randint(1,10),rng.choice(['pop','rock','jazz','electronic']),rng.randint(40,100)) for i in range(20)]
    sizes, times = [5,10,15,20], []
    for n in sizes:
        samples = []
        for _ in range(5):
            start = perf_counter(); generate_playlist(data[:n]); samples.append(perf_counter()-start)
        times.append(sum(samples)/len(samples))
        print(f'n={n:2d}: {times[-1]:.6f} seconds (mean of 5 runs)')
    if plot:
        import matplotlib.pyplot as plt
        plt.plot(sizes,times,marker='o'); plt.xlabel('Number of songs'); plt.ylabel('Runtime (seconds)'); plt.title('DP runtime'); plt.grid(); plt.tight_layout(); plt.savefig('runtime.png'); plt.close()
        score, indices = generate_playlist(SONGS)
        plt.plot(range(1,len(indices)+1),[SONGS[i]['energy'] for i in indices],marker='o'); plt.xlabel('Playlist position'); plt.ylabel('Energy'); plt.title('Playlist energy progression'); plt.tight_layout(); plt.savefig('energy.png'); plt.close()


class PlaylistTests(unittest.TestCase):
    def test_basic(self):
        # Slide 14's stated 175 is not optimal: all three fit in input order.
        self.assertEqual(generate_playlist([song(0,4,8,'rock',85),song(1,3,6,'pop',90),song(2,5,5,'rock',75)]),(250,[0,1,2]))
    def test_single(self):
        self.assertEqual(generate_playlist([song(0,5,7,'pop',80)]),(80,[0]))
    def test_energy(self):
        self.assertEqual(generate_playlist([song(0,4,2,'rock',70),song(1,4,9,'pop',90)]),(90,[1]))
    def test_genre(self):
        self.assertEqual(generate_playlist([song(i,3,6,'pop',50+10*i) for i in range(4)]),(210,[1,2,3]))
    def test_time(self):
        self.assertEqual(generate_playlist([song(0,40,6,'rock',100),song(1,30,6,'pop',90)]),(100,[0]))
    def test_empty(self):
        self.assertEqual(generate_playlist([]),(0,[]))
    def test_too_long(self):
        self.assertEqual(generate_playlist([song(0,100,5,'rock',80)]),(0,[]))
    def test_exact(self):
        self.assertEqual(generate_playlist(SONGS,3,exact=True),(95,[0]))
        self.assertEqual(generate_playlist(SONGS,1,exact=True),(None,[]))
    def test_artist(self):
        data=[song(i,3,6,'pop',50+i,'A') for i in range(3)]
        self.assertEqual(generate_playlist(data,artist_limit=2),(103,[1,2]))
    def test_weighted(self):
        data=[song(0,3,5,'pop',80),song(1,3,6,'rock',90)]
        self.assertEqual(generate_playlist(data,objective='weighted'),(221,[0,1]))
    def test_minimum(self):
        self.assertEqual(generate_playlist(SONGS,3,min_songs=2),(None,[]))
    def test_smoothness(self):
        data=[song(0,3,5,'pop',80),song(1,3,5,'rock',90)]
        self.assertEqual(generate_playlist(data,objective='smoothness'),(0,[0,1]))
    def test_mood(self):
        self.assertEqual(generate_playlist([song(0,3,8,'pop',90)],mood=True),(0,[]))
    def test_bruteforce(self):
        # Independently verify the basic DP against every subsequence.
        from itertools import combinations, groupby
        best=0
        for k in range(len(SONGS)+1):
            for seq in combinations(SONGS,k):
                if sum(s['duration'] for s in seq)>15: continue
                if any(abs(a['energy']-b['energy'])>2 for a,b in zip(seq,seq[1:])): continue
                if any(len(list(g))>3 for _,g in groupby(seq,key=lambda s:s['genre'])): continue
                best=max(best,sum(s['popularity'] for s in seq))
        self.assertEqual(generate_playlist(SONGS,15)[0],best)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',help='JSON file containing a list of song dictionaries')
    p.add_argument('--time',type=int,default=60)
    p.add_argument('--exact',action='store_true')
    p.add_argument('--objective',choices=['popularity','weighted','smoothness','diversity','combined'],default='popularity')
    for name,default in [('alpha',1),('beta',5),('gamma',3),('genre-bonus',5),('duration-penalty',0)]:
        p.add_argument('--'+name,type=float,default=default)
    p.add_argument('--artist-limit',type=int)
    p.add_argument('--mood',action='store_true')
    p.add_argument('--prefer',nargs='*',default=[])
    p.add_argument('--min-songs',type=int,default=0)
    p.add_argument('--test',action='store_true')
    p.add_argument('--benchmark',action='store_true')
    p.add_argument('--plot',action='store_true')
    a=p.parse_args()
    if a.test:
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(PlaylistTests)); raise SystemExit(not result.wasSuccessful())
    if a.benchmark or a.plot:
        benchmark(a.plot); return
    data=SONGS
    if a.dataset:
        with open(a.dataset,encoding='utf-8') as f: data=json.load(f)
    start=perf_counter()
    score,indices=generate_playlist(data,a.time,exact=a.exact,objective=a.objective,alpha=a.alpha,beta=a.beta,gamma=a.gamma,artist_limit=a.artist_limit,mood=a.mood,preferred_genres=a.prefer,genre_bonus=a.genre_bonus,min_songs=a.min_songs,duration_penalty=a.duration_penalty)
    elapsed=perf_counter()-start
    show_playlist(data,score,indices); print(f'Runtime: {elapsed:.6f} seconds')

if __name__=='__main__':
    main()

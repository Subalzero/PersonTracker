
pub fn hungarian_match<T, F> (list_a: &[T], list_b: &[T], heuristic: F) -> (Vec<(usize, usize)>, Vec<usize>, Vec<usize>)
    where F: Fn((usize, &T), (usize, &T)) -> f64, {
        // Step 1: Build the padded cost matrix
        let n = list_a.len();
        let m = list_b.len();
        let size = n.max(m);

        let mut cost = vec![vec![0.0f64; size]; size];

        for i in 0..n {
            for j in 0..m {
                cost[i][j] = heuristic((i, &list_a[i]), (j, &list_b[j]));
            }
        }

        let mut u = vec![0f64; size + 1];
        let mut v = vec![0f64; size + 1];
        let mut p = vec![0usize; size + 1];
        let mut way = vec![0usize; size + 1];

        for i in 1..=size {
            let mut minv = vec![f64::MAX; size + 1];
            let mut used = vec![false; size + 1];
            p[0] = i;
            let mut j0 = 0usize;

            loop {
                used[j0] = true;
                let i0 = p[j0];
                let mut delta = f64::MAX;
                let mut j1 = 0usize;

                for j in 1..=size {
                    if !used[j] {
                        let cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                        if cur < minv[j] {
                            minv[j] = cur;
                            way[j] = j0;
                        }
                        if minv[j] < delta {
                            delta = minv[j];
                            j1 = j;
                        }
                    }
                }
                for j in 0..=size {
                    if used[j] {
                        u[p[j]] += delta;
                        v[j] -= delta;
                    } else {
                        minv[j] -= delta;
                    }
                }

                j0 = j1;
                if p[j0] == 0 {
                    break;
                }
            }

            loop {
                let j1 = way[j0];
                p[j0] = p[j1];
                j0 = j1;
                if j0 == 0 {
                    break;
                }
            }
        }

        // Collect real matches, drop padding
        let mut matches = Vec::new();
        let mut matched_a = vec![false; n];
        let mut matched_b = vec![false; m];

        for j in 1..=size {
            let (i, j) = (p[j] - 1, j - 1);
            if i < n && j < m {
                matches.push((i, j));
                matched_a[i] = true;
                matched_b[j] = true;
            }
        }

        let unmatched_a = (0..n).filter(|&i| !matched_a[i]).collect();
        let unmatched_b = (0..m).filter(|&j| !matched_b[j]).collect();

        (matches, unmatched_a, unmatched_b)
}
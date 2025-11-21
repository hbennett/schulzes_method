"""
Copyright (C) 2025 Huck Bennett.
For comments or questions, please contact Huck Bennett at huck.bennett@colorado.edu.

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""

################################################################################

"""
References:

1. Schulze's 548-page (!) paper: https://arxiv.org/abs/1804.02973.
2. Schulze, M. A new monotonic, clone-independent, reversal symmetric, and condorcet-consistent single-winner election method. Soc Choice Welf 36, 267–303 (2011). 
3. Wikipedia article on Schulze's Method: https://en.wikipedia.org/wiki/Schulze_method.
4. Wikipedia article on the Widest Path Problem: https://en.wikipedia.org/wiki/Widest_path_problem.
"""

################################################################################

"""
An implementation of Schulze's Method for ranked-choice voting.

This implementation:
1. Uses the "margin" binary relation to compare pairwise voter preferences [1], Section 2.1, Example 1.
2. Allows for a partial order (rather than total order) of input candidates, but this partial order must be strict 
    (it does not allow for specifying equal preferences among candidates).
3. Does not implement the tie-breaking logic in [1], Section 5.

Usage:
python schulzes_method.py <file_name>

where <file_name> is a text file with one ranked-choice vote per line.
Each ranked-choice vote is a space-delimited sequence of candidate names,
with most preferred voters coming first like:

Ramanujan Lovelace Turing
Turing Ramanujan Lovelace
Lovelace Ramanujan Turing
Lovelace Ramanujan Turing
"""

################################################################################

import numpy as np
from sys import argv

def parse_file(file_name, complete_order = True):
    """
    Parses a file to retrieve a list of ranked-choice votes.

    Args:
        file_name (str): The file to parse.
        complete_order (bool): Whether each voter necessarily ranks each candidate.

    Returns:
        (list, dict): A pair consisting of a list of candidates and a dictionary where
            keys are ranked-choice votes and values are the number of times that they occur.
    """

    V = dict()
    candidates = set()

    f = open(file_name, 'r')
    for line in f:
        vote = tuple(line.strip().split())

        if vote in V:
            V[vote] += 1
        else:
            V[vote] = 1

        if not complete_order:
            candidates |= set(vote)
    f.close()

    if complete_order:
        # Use the candidates in an arbitrary vote as the entire set of candidates.
        candidates = next(iter(V.keys()))

    return list(candidates), V

def ranked_choice_votes_to_pref_matrix(candidates, V):
    """
    Converts a list of ranked-choice votes to a preference matrix.

    Args:
        candidates (list): A list of the candidates.
        V (dict): A dictionary where keys are ranked-choice votes and values are the
                number of times that they occur.        

    Returns:
        (numpy.ndarray, dict): A pair consisting of a preference matrix
            indexed by 0, ..., n - 1 and a dictionary with a map from indices to candidate names.
    """

    n = len(candidates)
    assert n > 0, "No candidates in input vote list."

    candidate_to_id = {candidates[i] : i for i in range(n)}
    id_to_candidate = {i : candidates[i] for i in range(n)}

    D = np.zeros((n, n), dtype=int)
    for vote in V.keys():
        vote_len = len(vote) # Number of candidates ranked by voter. Typically len_vote = n.
        for i in range(vote_len):
            for j in range(i + 1, vote_len):
                # Voter(s) prefers candidate vote[i] to candidate vote[j].
                D[candidate_to_id[vote[i]], candidate_to_id[vote[j]]] += V[vote]

    return D, id_to_candidate

def init_beatpath_strengths(D):
    """
    Initializes beatpath strengths based on the preference matrix, according to the "margin" of voter preferences. 
    This follows the choice on Wikipedia, and corresponds to [1], Section 2.1, Example 1.

    Corresponds to [1], Sec 2.3.1, Stage 1.

    Args:
        D (numpy.ndarray): A preference matrix.

    Returns:
        numpy.ndarray: A matrix of beatpath strengths using only pairwise preferences.
    """

    n = len(D) # Number of candidates.
    P = np.empty((n, n), dtype=int)

    for i in range(n):
        for j in range(i + 1, n):
            P[i, j] = D[i, j] - D[j, i]
            P[j, i] = -P[i, j]

    return P

def widest_path_FW(P_in):
    """
    A variant of the Floyd-Warshall algorithm for solving the Widest Path Problem [4].
    Corresponds to [1], Sec 2.3.1, Stage 2.
    
    Args:
        P_in (numpy.ndarray): A matrix P_in with P_in[i, j] equal to the width of the edge from i to j.

    Returns:
        numpy.ndarray: A matrix P with P[i, j] equal to the maximum width of a path (i.e., maximum strength of a beatpath) from i to j.
    """

    P = P_in.copy()
    n = len(P)

    # At the kth iteration, update beatpath strengths to consider beatpaths through vertex/candidate k.
    for k in range(n):
        for i in range(n):
            if i != k:
                for j in range(n):
                    if (j != k) and (j != i):
                        P[i, j] = max(P[i, j], min(P[i, k], P[k, j]))

    return P

def compute_winners(P):
    """
    Computes the winners from a matrix of maximum beatpath strengths. 
    Corresponds to [1], Sec 2.3.1, Stage 3.

    Args:
        P (numpy.ndarray): A matrix P with P[i, j] equal to the maximum width of a path (i.e., maximum strength of a beatpath) from i to j.

    Returns:
        (set, set): A pair consisting of all Schulze's Method winners and a set of pairs consisting of the binary relation O corresponding
            to the partial order on candidates decided by Schulze's Method.
    """

    n = len(P)
    non_winners = set()
    O = set() # This set O matches Schulze's notation, but is probably better represented as an n x n binary matrix.

    for i in range(n):
        for j in range(i + 1, n):
            if P[i, j] > P[j, i]:
                non_winners |= set([j])
                O |= set([(i, j)])
            elif P[j, i] > P[i, j]:
                non_winners |= set([i])
                O |= set([(j, i)])
    
    S = set(range(n)) - non_winners # Define S explicitly to match Schulze's notation.

    return S, O

# Parse and format input.
file_name = argv[1]
candidates, V = parse_file(file_name)
D, id_to_candidate = ranked_choice_votes_to_pref_matrix(candidates, V)

# The three stages of Schulze's Method as described in [1], Sec 2.3.1.
P_in = init_beatpath_strengths(D) # Stage 1.
P = widest_path_FW(P_in) # Stage 2.
S, O = compute_winners(P) # Stage 3.

# Print winners.
winners = [id_to_candidate[id] for id in S]
print("The winner(s) is/are:", sorted(winners))

# Print all pairwise preferences.
pairwise_prefs = [str(id_to_candidate[x]) + " > " + str(id_to_candidate[y]) for (x, y) in O]
print("Pairwise preferences are:", sorted(pairwise_prefs))
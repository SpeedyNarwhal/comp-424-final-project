"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time
import json

MAX_DEPTH = 10
WIN = 10 ** 6   # score heuristic value
THREAT_SCORE = WIN / 10
TIME_BUDGETS = (1.99, 1.95, 1.90)
PIECE_WEIGHT = (1, 3, 6)  # for small, medium & large pieces in reserve, we can tweak this later

class SearchTimeout(Exception): pass

LINES = ([[(i, j) for j in range(BOARD_SIZE)] for i in range(BOARD_SIZE)] + # 4 rows
        [[(j, i) for j in range(BOARD_SIZE)] for i in range(BOARD_SIZE)] + # 4 cols
        [[(i, i) for i in range(BOARD_SIZE)],
         [(i, BOARD_SIZE-1-i) for i in range(BOARD_SIZE)]]) # 2 diagonals


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.turn_count = 0
        self.time_overruns = 0

        # TODO: Take advantage of this 30 seconds to set up agent

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.

        root_ply = 2 * self.turn_count + player - 1
        self.turn_count += 1

        immediate_win_found = False

        # Move ordering: prioritize cells that are part of more live lines (no obstacle)
        ownersIni, _ =  top_view(board)
        livelines = [line for line in LINES if all(ownersIni[r, c] != OBSTACLE for r, c in line)]
        cellVal = {(row, col): sum((row, col) in line for line in livelines)
                   for row in range(BOARD_SIZE) for col in range(BOARD_SIZE)}

        def sortKey(move):
            return -cellVal[move.dest]

        time_budget = TIME_BUDGETS[self.time_overruns]
        deadline = start + time_budget
        def check_time():
            if time.perf_counter() >= deadline: raise SearchTimeout()

        def evaluate(board, reserves, player, opponent, current):
            check_time()
            owners, sizes = top_view(board)

            def biggest_piece(player):
                """Return size of the biggest piece <player> can still place."""
                usable = []

                for size in (SMALL, MEDIUM, LARGE):
                    has_destination = np.any((owners != OBSTACLE) & (sizes < size))

                    # Reserves that can be moved somewhere
                    if reserves[player, size] > 0 and has_destination:
                        usable.append(size)

                    # Board pieces that can be moved somewhere
                    if ALLOW_MOVES and has_destination:
                        if np.any((owners == player) & (sizes == size)):
                            usable.append(size)

                return max(usable, default=-1) # -1 if no valid moves

            biggest_pieces = {player: biggest_piece(player), opponent: biggest_piece(opponent)}

            def line_score(player, opponent, cells):
                """Value of a line for player."""
                value = 0
                count = 0
                for owner, size in cells:
                    if owner == opponent and size >= biggest_pieces[player]:
                        return 0, count # opp piece that cannot be covered blocks the whole line
                    elif owner == player:
                        # a coverable piece is slightly less valuable
                        value += 1 if size >= biggest_pieces[opponent] else 0.75 # can tweak later
                        count += 1
                return (10 ** value if count else 0), count

            score = 0
            pThreats = 0
            oThreats = 0
            for line in LINES:
                cells = [(owners[row, col], sizes[row, col]) for row, col in line]
                if all(owner != OBSTACLE for owner, _ in cells):
                    playerScore, playerCount = line_score(player, opponent, cells)
                    oppScore, oppCount = line_score(opponent, player, cells)
                    score += playerScore - oppScore

                    if playerScore > 0 and playerCount == WIN_LENGTH - 1: pThreats += 1
                    if oppScore > 0 and oppCount == WIN_LENGTH - 1: oThreats += 1

            if current == player:
                if pThreats: score += THREAT_SCORE
                elif oThreats >= 2: score -= THREAT_SCORE
            else:
                if oThreats: score -= THREAT_SCORE
                elif pThreats >= 2: score += THREAT_SCORE

            return score

        def alphabeta(board, reserves, player, opponent, depth, alpha, beta, maximizing, ply):
            check_time()

            current_player = player if maximizing else opponent

            is_over, winner, _ = check_endgame(board, reserves, current_player, ply)
            if is_over:
                if winner == player:
                    immediate_win_found = True
                    return WIN + depth
                elif winner == opponent:
                    return -WIN - depth
                else:
                    return 0

            check_time()
            if depth == 0: return evaluate(board, reserves, player, opponent, current_player)
            valid_moves = get_valid_moves(board, reserves, current_player)
            if not valid_moves: return evaluate(board, reserves, player, opponent, current_player)
            valid_moves.sort(key=sortKey)

            check_time()
            if depth == 0 or not valid_moves:
                return evaluate(board, reserves, player, opponent, current_player)

            if maximizing:
                for move_index, move in enumerate(valid_moves, start=1):
                    check_time()
                    b, r = copy_state(board, reserves)
                    execute_move(b, r, current_player, move)
                    value = alphabeta(b, r, player, opponent, depth-1, alpha, beta, False, ply + 1)
                    alpha = max(alpha, value)
                    if alpha >= beta:
                        return beta
                return alpha
            else:
                for move_index, move in enumerate(valid_moves, start=1):
                    check_time()
                    b, r = copy_state(board, reserves)
                    execute_move(b, r, current_player, move)
                    beta = min(beta, alphabeta(b, r, player, opponent, depth - 1, alpha, beta, True, ply + 1))
                    if alpha >= beta:
                        return alpha
                return beta

        def get_best_move(board, reserves, player, opponent, depth, available_scores):
            best_val, best_move = -np.inf, None
            timed_out = False

            root_moves = get_valid_moves(board, reserves, player)
            root_moves.sort(key=sortKey) # static order first
            root_moves.sort(key=lambda m: available_scores.get(repr(m), (None, -np.inf, depth))[1], reverse=True)

            for move in root_moves:

                try:
                    check_time()

                    b, r = copy_state(board, reserves)
                    execute_move(b, r, player, move)
                    winner = check_winner(b, player)
                    if winner == player:
                        val = WIN + depth
                    elif winner == opponent:
                        val = -WIN - depth
                    else:
                        val = alphabeta(b, r, player, opponent, depth-1, -np.inf, np.inf, False, root_ply + 1)

                except SearchTimeout:
                    # This root move wasnt fully evaluated
                    timed_out = True
                    break

                # Update this move's latest fully evaluated score.
                available_scores[repr(move)] = (move, val, depth)

                # Only record a move after its entire search has completed
                if val > best_val:
                    best_val, best_move = val, move

                if winner == player:
                    break

            return best_val, best_move, not timed_out

        # IDS where we update the val of each move at each depth
        best_val, best_move = -np.inf, None

        available_scores = {}

        for depth in range(1, MAX_DEPTH + 1):

            try:
                check_time()
                val, move, iteration_completed = get_best_move(board, reserves, player, opponent, depth, available_scores)

            except SearchTimeout:
                # Timeout happened before get_best_move could start
                val, move = -np.inf, None
                iteration_completed = False

            if iteration_completed:
                # Depth completed, always take best move
                best_val, best_move = val, move

            else:
                # Depth didnt complete, only use result if better than previous depth's best move
                timed_out = True
                # pick best move among completed root moves at current depth, already sorted
                if move is not None:
                    best_move, best_val, best_move_depth = move, val, depth
                # if available_scores:
                #     best_move, best_val, best_move_depth = max(available_scores.values(), key=lambda x: x[1])

            if not iteration_completed or immediate_win_found:
                break

        used_random_fallback = best_move is None
        chosen_move = random_move(board, reserves, player) if used_random_fallback else best_move

        # Check if we got a time strike
        step_elapsed = time.perf_counter() - start

        if step_elapsed > STEP_TIME_LIMIT:
            self.time_overruns = min(self.time_overruns + 1, len(TIME_BUDGETS) - 1)

        return chosen_move
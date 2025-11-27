import chess

board = chess.Board()

print(board)

while True :

    move = input("Enter a move: ")
    make_move = chess.Move.from_uci(move)

    board.push(make_move)

    print(board)


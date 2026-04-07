PLAIN_PATH  = "/home/divyanshu-jain/Assignments/Sem2/NLP/Assignment-3/assignment3-D1vyanshu1/data/plain.txt"
CIPHER_PATH = "/home/divyanshu-jain/Assignments/Sem2/NLP/Assignment-3/assignment3-D1vyanshu1/data/cipher_00.txt"


def split_cipher_words(cipher_line):
    return cipher_line.split('9')


# 🔥 CHANGE THIS LINE NUMBER
LINE_IDX = 10   # <-- change this to any line you want


# ── Load files ───────────────────────────────────────────

with open(PLAIN_PATH, encoding="utf-8") as f:
    plain_lines = f.read().split('\n')

with open(CIPHER_PATH, encoding="utf-8") as f:
    cipher_lines = f.read().split('\n')


pl = plain_lines[LINE_IDX]
cl = cipher_lines[LINE_IDX]

print("=" * 60)
print(f"Line index: {LINE_IDX}")
print("=" * 60)

print("\nPlain sentence:")
print(pl)

print("\nCipher sentence:")
print(cl)


# ── Split ───────────────────────────────────────────────

plain_words = pl.split(" ")
cipher_chunks = split_cipher_words(cl)

print("\n" + "-" * 60)
print(f"{'WORD':<20} | {'LEN':<5} || {'CIPHER CHUNK':<30} | {'LEN':<5}")
print("-" * 60)


# ── Compare ─────────────────────────────────────────────

for pw, cc in zip(plain_words, cipher_chunks):
    print(f"{pw:<20} | {len(pw):<5} || {cc[:30]:<30} | {len(cc):<5}")

    if len(cc) == 2 * len(pw):
        print(" " * 22 + "✓ matches 2x rule")
    else:
        print(" " * 22 + "✗ mismatch")


# ── Final check ─────────────────────────────────────────

if len(plain_words) != len(cipher_chunks):
    print("\n⚠ Word count mismatch!")
else:
    print("\n✓ Word counts match perfectly!")
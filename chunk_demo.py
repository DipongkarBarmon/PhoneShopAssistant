# text = (
#     "RETURNS\nYou can return a phone within 7 days if the box is sealed.\n\n"
#     "REFUNDS\nApproved refunds are paid back within 5 to 7 working days."
# )

# # Way 1: cut every 60 characters
# print("--- Way 1: fixed size (60 characters) ---")
# for i in range(0, len(text), 60):
#     print(repr(text[i:i + 60]))

# # Way 2: cut at blank lines (by section)
# print("--- Way 2: by section ---")
# for piece in text.split("\n\n"):
#     print(repr(piece))


text = """WARRANTY
Samsung and Xiaomi phones have a 12 month official warranty.
It covers manufacturing defects only.

RETURNS
You can return a phone within 7 days if the box is sealed.
Delivery charges are not refunded."""

chunks = []
for section in text.split("\n\n"):          # structure-aware: one section at a time
    lines = section.split("\n")
    title = lines[0]                         # the first line is the heading
    for line in lines[1:]:                   # the other lines are the content
        chunks.append(f"{title}: {line}")    # add the title in front (context)

for chunk in chunks:
    print(chunk)
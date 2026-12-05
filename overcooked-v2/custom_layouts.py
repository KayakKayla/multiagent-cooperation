from jaxmarl.environments.overcooked_v2.layouts import Layout, overcooked_v2_layouts


# W is wall
# A is chef starting spot
# O is onion supply
# P is the pot
# B is plate supply
# X is delivery spot

def add_layout(name, layout):
    overcooked_v2_layouts[name] = Layout.from_string(
        layout, possible_recipes=[[0, 0, 0]]
    )

grid = """\
WPOWBXW
W  A  W
W     W
W  A  W
WWWPWWW
"""
overcooked_v2_layouts["custom_01"] = Layout.from_string(
    grid, possible_recipes=[[0, 0, 0]]
)

grid = """\
WWPWBWW
W     W
W  A  WW
W      X
O  A  WW
WWWPWWW
"""
overcooked_v2_layouts["custom_10"] = Layout.from_string(
    grid, possible_recipes=[[0, 0, 0]]
)

grid = """\
WOPWBXW
W  A  W
W  A  W
WWWPWWW
"""
overcooked_v2_layouts["custom_07"] = Layout.from_string(
    grid, possible_recipes=[[0, 0, 0]]
)


grid = """\
WWWWWWW
W  A  W
B     P
W     W
W  A  X
WWWPWOW
"""
overcooked_v2_layouts["custom_08"] = Layout.from_string(
    grid, possible_recipes=[[0, 0, 0]]
)

grid = """\
WWWWWWW
WX A  W
B     P
W  W WW
W  A W
WOWPWW
"""
overcooked_v2_layouts["custom_09"] = Layout.from_string(
    grid, possible_recipes=[[0, 0, 0]]
)

grid = """\
   WWPWW
   W A W
   W   W
WWWW   WWWW
B         X
WWWW   WWWW
   W   W
   W A W
   WWOWW
"""
overcooked_v2_layouts["custom_11"] = Layout.from_string(
    grid, possible_recipes=[[0, 0, 0]]
)

grid = """\
  WWPWW
  W A W
  W   W
WWW   WWW
B       X
WWW   WWW
  W   W
  W A W
  WWOWW
"""
overcooked_v2_layouts["custom_12"] = Layout.from_string(
    grid, possible_recipes=[[0, 0, 0]]
)

grid = """\
WWWWWWWWW
W      AW
W       W
W       W
W       X
W       P
W       B
W       O
WA      W
WWWWWWWWW
"""
overcooked_v2_layouts["custom_13"] = Layout.from_string(
    grid, possible_recipes=[[0, 0, 0]]
)

add_layout("custom_14", """\
WWWWWWW
WAA   W
W     X
W     P
W     B
W     O
WWWWWWW
""")

add_layout("custom_15", """\
WWWWW
W   X
W A P
W A B
W   O
WWWWW
""")

add_layout("custom_16", """\
WWWWWWWWW
W      AW
W       W
W       W
W       X
P       W
B       W
W       O
WA      W
WWWWWWWWW
""")
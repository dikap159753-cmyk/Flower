from __future__ import annotations

import argparse
import math
import multiprocessing
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 1080, 1920
VIDEO_SCALE = 4 / 3
FPS = 30
VIDEO_FOLDER = "video"
INTRO_SECONDS = 4.0
LOOP_SECONDS = 11.0
BACKGROUND = (0, 0, 0)
SEED = 31
VIEW_WIDTH = 1.0
WORKERS = max(1, min(6, (os.cpu_count() or 2) - 2))

STEM_LEAD, STEM_SECONDS = 1.1, 1.35
LEAF_TIMES = (0.5, 1.9)
PETAL_STAGGER, PETAL_SECONDS = 0.5, 1.6
DETACHED_SPEED = 300.0
LINE_SHARE, FILL_SHARE = (0.0, 0.50), (0.26, 0.86)
SPARKLE_TIMES = (2.4, 3.7)
LINE_LIGHT, HEAD_LIGHT, BLOOM_FLASH = 1.25, 1.0, 0.20
CLOSED_TURN, CLOSED_LIMIT = 0.72, 0.75
CLOSED_WIDTH, CLOSED_LENGTH = 0.34, 0.78

FRAME_WIDTH = 584.0
CAMERA_CENTER = (287.0, 492.0)
SPRITE_DETAIL = 1.25
SUPERSAMPLE = 2

CHAR_SIZE = 6.75
LINE_HEIGHT = 0.90
BOLD = True
CELL_SAMPLES = (3, 5)
CELL_FILL = 0.62
BRIGHTNESS = 1.22
SHARPNESS = 0.85
GLOW_TINT = 0.25
EDGE_CONTRAST, EDGE_SHARE = 0.06, 0.21
EDGE_FILL = 0.35
EDGE_LIGHT = 1.12
DARKEST_LETTER = 0.035
FONT_NAMES = "consolas,jetbrainsmono,couriernew,dejavusansmono,menlo,monospace"
HUD_SIZE, HUD_MARGIN = 26, 56
USERNAME = "diamondart.dev"
HUD_COLOR = (225, 225, 230)
HUD_DIM = (118, 116, 130)

GROUND = 960.0
SWAY, SWAY_HEIGHT = 9.0, 900.0
NOD, BREATH_TURN, BREATH_SIZE = 1.5, 1.3, 0.018
GLOW_BREATH = 0.28

OPAL_COLORS = ((90, 150, 255), (125, 125, 255), (80, 190, 255), (120, 220, 255), (170, 200, 255))
OPAL_SHARE, OPAL_TURNS = 0.46, 1
OPAL_SPREAD = (0.85, 0.28, 0.16)
OPAL_SHEEN, OPAL_SHEEN_SHARPNESS = 0.34, 5

VEINS, FINE_VEINS = 0.21, 0.048
VEIN_LIGHT, VEIN_DARK, VEIN_FOLD = 0.50, 0.44, 0.19
RUFFLE = 2.4
RIM_WIDTH = (1.4, 5.5)
RIM_LIGHT = 0.62
RIM_COLOR = (244, 240, 255)
LINE_COLOR = (170, 205, 255)
SHADOW = 0.62

SWEEP_TIMES = ((0.02, 0.07), (0.54, 0.59))
SWEEP_WIDTH, SWEEP_SLANT = 13.0, 0.55
SWEEP_LIGHT, SWEEP_GAIN = 0.40, 0.75
SWEEP_COLOR = (205, 232, 255)
SPARKLES, AIR_SPARKLES = 52, 34
SPARKLE_REACH = (8.0, 24.0)
SPARKLE_WIDTH = 0.85
SPARKLE_RATE = (3, 7)
SPARKLE_LIGHT = 2.6
SPARKLE_SHARPNESS = 7.0
SPARKLE_COLORS = ((245, 250, 255), (210, 228, 255), (190, 215, 255))

STEM_DARK, STEM_BODY, STEM_SHINE = (26, 34, 12), (86, 104, 38), (176, 182, 104)
STEM_RIM = (96, 190, 168)
STEM_NECK = (214, 158, 52)
STEM_FADE = (945.0, 850.0)
STEMS = (
    (((221, 419), (280, 496), (312, 600), (302, 720), (291, 830), (306, 950)), 8.0, 1),
    (((306, 298), (306, 400), (309, 480), (342, 660), (362, 780), (362, 950)), 8.6, 2),
    (((404, 600), (440, 672), (447, 750), (434, 860), (402, 950)), 7.6, 3),
    (((280, 769), (302, 826), (322, 880), (342, 950)), 8.2, 0),
)
LEAF = (((352, 950), (366, 950), (388, 950)), ((330, 880), (352, 880), (385, 880)), ((324, 812), (331, 780), (350, 815)))
LEAF_COLORS = ("030806 040c0a 030a08 030a08 030806 0e2a1e 164030 12382a 0e3428 0c302c "
               "1c4428 2a6644 1f5a42 17504a 1a6458 5a5a30 3c8a5c 4ca084 48a898 64c0b0")

FLOWERS = (
    ((280, 778), (-0.35, -0.94), 0.95, (
        (((260, 782), (266, 776)), ((190, 775), (195, 752)), ((120, 757), (130, 735), (140, 715)),
         ((95, 737), (76, 716), (72, 700), (80, 692), (90, 682), (102, 681), (114, 690), (126, 704))),
        (((284, 776), (290, 772)), ((270, 700), (295, 705), (312, 735)), ((250, 620), (290, 640), (332, 700)),
         ((240, 590), (240, 582), (250, 582), (278, 598), (305, 622), (340, 660), (342, 682))),
        (((276, 772), (284, 772)), ((225, 725), (250, 710), (268, 700)), ((185, 690), (210, 655), (242, 640)),
         ((162, 683), (156, 658), (160, 625), (173, 599), (190, 591), (200, 592), (209, 575), (228, 581), (242, 592))),
        (((279, 774), (286, 774)), ((264, 720), (280, 715), (294, 720)), ((250, 655), (270, 655), (293, 675)),
         ((236, 593), (250, 600), (268, 620), (280, 622), (287, 637))),
        (((270, 786), (275, 780)), ((222, 808), (215, 797), (213, 782)), ((170, 805), (165, 780), (170, 750)),
         ((140, 803), (122, 792), (115, 777), (120, 762), (116, 735), (119, 712), (130, 701))),
        (((272, 781), (281, 778)), ((215, 785), (235, 755), (264, 738)), ((165, 750), (205, 720), (259, 712)),
         ((127, 712), (140, 698), (150, 684), (166, 684), (200, 668), (220, 673), (245, 678), (260, 692))),
    )),
    ((228, 426), (-0.62, -0.78), 1.25, (
        (((232, 420), (238, 415)), ((225, 355), (240, 350), (254, 350)), ((205, 270), (225, 268), (253, 290)),
         ((180, 230), (165, 213), (150, 197), (163, 201), (180, 204), (198, 213), (228, 246))),
        (((232, 420), (238, 418)), ((245, 385), (255, 385), (263, 383)), ((254, 345), (270, 345), (284, 345)),
         ((254, 318), (272, 306), (296, 312))),
        (((222, 425), (228, 420)), ((170, 350), (190, 340), (205, 330)), ((140, 310), (155, 282), (182, 270)),
         ((118, 290), (115, 272), (119, 250), (134, 241), (142, 228), (156, 224), (167, 231), (177, 240))),
        (((212, 432), (222, 428)), ((160, 434), (163, 420), (170, 406)), ((105, 427), (105, 400), (112, 368)),
         ((60, 405), (47, 392), (48, 365), (43, 352), (51, 340), (48, 318), (55, 304), (65, 308))),
        (((215, 430), (226, 424)), ((165, 414), (180, 392), (202, 385)), ((105, 366), (125, 345), (150, 335), (174, 345)),
         ((65, 314), (62, 298), (72, 288), (88, 281), (116, 286), (140, 286), (169, 299), (168, 320))),
        (((222, 425), (232, 420)), ((186, 382), (205, 365), (222, 355), (243, 362)), ((160, 350), (185, 312), (210, 290), (233, 305)),
         ((154, 336), (168, 302), (168, 270), (166, 238), (180, 227), (195, 232), (212, 255))),
        (((200, 434), (210, 431)), ((150, 442), (150, 432), (150, 424)), ((100, 452), (95, 432), (100, 418)),
         ((62, 466), (45, 455), (28, 438), (20, 418), (26, 403), (42, 399), (62, 408))),
        (((215, 438), (222, 430)), ((186, 473), (180, 450), (186, 419)), ((130, 490), (115, 465), (122, 435)),
         ((92, 497), (62, 492), (46, 485), (52, 472), (70, 455), (92, 440))),
    )),
    ((306, 308), (0.0, -1.0), 1.55, (
        (((296, 303), (312, 303)), ((268, 250), (285, 250), (305, 250)), ((238, 190), (270, 185), (303, 185)),
         ((216, 132), (222, 95), (240, 66), (262, 54), (280, 48), (300, 58), (301, 82), (314, 94), (316, 114))),
        (((290, 306), (300, 306)), ((238, 266), (255, 262), (265, 260)), ((193, 211), (210, 200), (228, 198)),
         ((168, 145), (165, 112), (170, 98), (177, 89), (180, 104), (190, 108), (206, 128))),
        (((309, 310), (318, 310)), ((345, 272), (370, 276), (402, 280)), ((382, 200), (405, 205), (425, 212), (448, 215)),
         ((400, 150), (417, 122), (430, 118), (439, 111), (447, 119), (459, 106), (472, 113), (478, 135), (473, 165))),
        (((306, 309), (317, 307)), ((300, 250), (325, 252), (345, 255), (369, 266)),
         ((282, 200), (315, 185), (350, 180), (385, 185), (401, 195)),
         ((273, 180), (274, 150), (300, 128), (335, 98), (365, 82), (383, 66), (402, 85), (417, 122), (414, 155))),
        (((294, 308), (306, 306)), ((238, 266), (258, 260), (275, 256), (296, 262)), ((198, 206), (215, 195), (240, 195), (268, 206)),
         ((188, 158), (190, 140), (205, 126), (222, 128), (243, 130), (262, 143), (268, 160))),
        (((300, 308), (311, 305)), ((262, 265), (285, 262), (305, 265), (324, 291)), ((253, 224), (270, 222), (297, 228), (332, 276)),
         ((262, 196), (272, 187), (283, 192), (300, 200), (315, 215), (327, 232), (331, 258))),
    )),
    ((405, 606), (0.05, -1.0), 1.75, (
        (((380, 604), (390, 590)), ((320, 592), (330, 570), (350, 553)), ((275, 569), (290, 540), (327, 518)),
         ((257, 542), (247, 515), (250, 498), (259, 488), (262, 502), (281, 492), (290, 478), (302, 474), (315, 488))),
        (((415, 575), (455, 585)), ((425, 500), (450, 500), (475, 520), (495, 548)), ((422, 440), (455, 435), (485, 455), (512, 500)),
         ((418, 404), (428, 391), (448, 385), (462, 380), (482, 389), (502, 418), (515, 450), (517, 478))),
        (((385, 590), (425, 590)), ((346, 540), (380, 525), (410, 520), (432, 530)), ((317, 485), (355, 455), (395, 455), (438, 470)),
         ((297, 452), (296, 437), (318, 428), (316, 405), (332, 386), (360, 376), (385, 391), (408, 408), (428, 411), (441, 436))),
        (((456, 580), (478, 576)), ((465, 550), (480, 547), (495, 547)), ((483, 510), (492, 505), (505, 505)),
         ((484, 470), (486, 450), (494, 438), (506, 444), (512, 466))),
        (((402, 612), (455, 588)), ((386, 636), (425, 640), (470, 622), (494, 573)),
         ((368, 651), (415, 657), (480, 650), (520, 610), (525, 555)),
         ((356, 661), (380, 661), (404, 676), (425, 672), (460, 665), (490, 671), (532, 655), (544, 630), (550, 604), (541, 578), (541, 545))),
        (((440, 604), (452, 576)), ((462, 625), (470, 600), (484, 573)), ((490, 621), (495, 595), (505, 560)),
         ((516, 605), (530, 585), (537, 560), (526, 543))),
        (((497, 611), (502, 610)), ((496, 570), (529, 572)), ((519, 541), (541, 541)), ((531, 512), (551, 512)),
         ((534, 495), (543, 487), (550, 500))),
        (((355, 661), (378, 660), (398, 666), (412, 678), (430, 671)), ((345, 674), (370, 681), (398, 685), (420, 680), (432, 672))),
        (((310, 667), (325, 669), (345, 663), (358, 656)), ((309, 673), (318, 682), (338, 682), (360, 668))),
        (((385, 611), (396, 621)), ((345, 608), (355, 628), (368, 628)), ((312, 602), (325, 645), (352, 645)),
         ((310, 640), (313, 655), (308, 669), (325, 670), (345, 664), (355, 651))),
        (((395, 618), (402, 612)), ((350, 620), (355, 600), (368, 574)), ((305, 614), (308, 590), (332, 555)),
         ((280, 600), (276, 592), (281, 580), (270, 570), (275, 557), (285, 569), (300, 566), (320, 550))),
        (((396, 619), (408, 616)), ((366, 607), (376, 597), (390, 592)), ((333, 580), (342, 570), (356, 563)),
         ((320, 563), (318, 553), (330, 545), (340, 540))),
        (((405, 618), (425, 619)), ((383, 593), (410, 590), (430, 595), (452, 604)), ((352, 567), (390, 560), (425, 565), (463, 583)),
         ((331, 547), (331, 536), (340, 532), (361, 538), (384, 528), (402, 538), (428, 542), (441, 540), (463, 562))),
    )),
)
STAMEN_FLOWER, STAMEN_LAYER = 3, 4
STAMENS = (
    (((406, 562), (398, 534), (389, 506)), 4.6, (150, 92, 8), (240, 168, 40)),
    (((402, 560), (394, 535), (382, 519)), 2.8, (170, 90, 10), (250, 170, 60)),
    (((436, 560), (434, 534), (440, 503)), 4.4, (166, 80, 8), (252, 160, 40)),
    (((446, 566), (456, 547), (466, 534)), 3.2, (170, 104, 20), (255, 204, 84)),
    (((414, 566), (413, 540), (411, 515)), 9.5, (112, 104, 10), (222, 208, 62)),
    (((405, 532), (402, 521), (402, 510)), 5.6, (128, 124, 14), (236, 228, 96)),
    (((418, 532), (421, 522), (420, 512)), 5.4, (128, 124, 14), (228, 218, 84)),
    (((411, 527), (411, 515), (412, 504)), 6.4, (140, 134, 20), (250, 244, 138)),
)
PETAL_COLORS = (
    "18264f 1f3263 28437a 31549a 3b64af 1d2b58 263766 304e82 3b5b99 4567a8 202c55 27375f 344c7e 4060a0 4b70b5 26365e 36558d 4967a3 5a78b8 3b4778",
    "1b315e 244571 2a5287 315fa0 3d70b8 20375f 2b4775 35588f 3f67a4 4977b7 223a68 2d4b78 3a6096 4772a8 527fb8 294769 3d6092 537fb0 648fbe 50769e",
    "263e70 2e4d82 345893 3c65a1 466fb0 294675 31528a 3b619f 4b70b2 567ebf 2a4777 35578d 4169a3 517bb8 5d89c5 304e7d 3e6298 527caf 658fbf 668dca",
    "314e7e 37568b 405f98 496aa5 5574b2 355282 3d5c91 496ba2 577bb4 648ac2 3a5689 45689f 527bb0 6190bf 70a0ce 3d5b96 4b70a8 5c82b6 6a93c4 759bcf",
    "3d5d91 47689d 5071a8 5a7ab3 647fc0 41668f 4c719f 577ba9 668ab5 7597c1 446d9e 527dab 628cb8 7399c5 82a5d1 4d759f 5b83ad 6d94bc 7da0c8 91add3",
    "18264f 1f3263 28437a 31549a 3b64af 1d2b58 263766 304e82 3b5b99 4567a8 202c55 27375f 344c7e 4060a0 4b70b5 26365e 36558d 4967a3 5a78b8 3b4778",
    "526fa1 5b78a8 647fac 6d87b3 768fb9 5878a8 647fb0 718ab9 829ac5 92a6cf 5d7da8 6c8db3 7d9bbf 8ca8cb 9bb4d7 6683a8 7895b4 8aa2c0 9dafcc adbcda",
    "4a78aa 5786b5 6594c0 72a1ca 82add3 4f7fab 5f8db8 709cc7 80aad0 91b7da 5684b1 6795c0 78a3c9 89afd2 99bcdb 628eb8 75a0c6 87abd0 99b7d8 a8c3e1",
    "597fab 6689b6 738fc1 829ecb 91abd5 5f82a9 6d90b5 7b9cc1 8aaacd 99b6d8 647fa7 7291b5 819fc2 91adcc 9fbad7 718ba9 829eba 94adc8 a3bbd4 b2c7df",
    "5b84b2 698fc0 779bcc 86a8d7 95b4df 658cb7 739bc3 82a9cf 92b6da 9fc1e3 688fb7 7aa3cb 8bb1d3 9cbee0 accbe5 739fc8 86add3 99bbe0 acc9e8 bbd6ec",
    "668eae 739ab8 82a6c1 91b1ca a0bdd3 6c92b0 7ba0b9 8aaec3 9bbacd abc7d6 7397b2 84a3bc 94b1c6 9fc1d1 afcce0 7a9db5 8aacc2 9abbd2 adc8dc bdd4e7",
    "526fa1 5b78a8 647fac 6d87b3 768fb9 5878a8 647fb0 718ab9 829ac5 92a6cf 5d7da8 6c8db3 7d9bbf 8ca8cb 9bb4d7 6683a8 7895b4 8aa2c0 9dafcc adbcda",
    "6a8daf 799ab8 88a5c0 96afca 9fbcd3 718faf 819ebc 91adca 9fbdd5 adc8df 748faf 849dbd 95b0cc a3c0dc b2cbe5 7d9cb7 8daac5 9cbdd7 abd0e3 bbdcf0",
    "6589ad 7395b7 809fc1 8fa9ca 9fb7d3 6b8daf 7b9cb8 8aacc7 99b9d2 a8c5df 738fad 839fba 93afc9 a2bdd8 b1cbe3 7b99b1 8aa8c2 9ab8d1 a9c7de b6d1e7",
    "7194b5 809fbf 8faac8 9cb9d2 aac4dc 789bbd 86a4c5 95b1cf a3c0d8 b1cee2 809ebd 8eabc9 9cb9d5 abc7e0 bacfe8 85a3c1 95b3cf a3c1dc b1cee5 c1dbef",
    "668bb2 759bbe 849fc8 93adc9 a1bcd5 6e94b7 7da3c4 8cadcc 9abbd7 a8c7df 789bb7 87a9ca 96b8d5 a5c6e1 b3d3eb 819fc0 91b1d0 a1bfdc b1cce8 c1d7ef",
    "4b78a8 5988b5 668fbf 759cca 84abd4 527fae 608ebb 709ec8 81abd2 91b8dc 567fb1 6690c1 769fd1 87afda 99bfdf 5d86b7 729bc6 82a7d1 93b4dc a6c5e6",
    "527dab 6090b8 709ec4 82acd0 92b8dc 597fb1 6a91bd 7ca3c9 8cafd2 9bc0de 6287b5 729bc2 83a9cf 94b8d7 a4c7e2 6a91b8 7ba5cc 8fb3d7 a1c4df b2cfe9",
    "5683b1 6694be 74a1c8 82afd2 93bcd9 5d89b4 6e99bf 7fa7ca 90b6d5 a0c4dd 6489ae 759db9 86aaca 96bad4 a6c7e0 739dc1 84adcf 95b9d9 a5c8e3 b5d4eb",
    "557fab 648fb5 739ebf 82acc8 91bad1 5b85b1 6b95bc 7da4c7 8eb2d1 9fc1da 6189b1 729ec3 82abd0 93bddb a2c8e5 6b93b9 7ca7cc 8db6d6 9ec4df adcbe7",
    "597ea9 668ab3 7396bc 829fc5 91acce 607fab 708db7 809cc1 90aacb 9fb7d4 6686b0 769abc 879bc3 97b2c7 a4c1d2 708ba9 809ec0 91acd0 a2bad8 b1c4df",
    "527aa7 628ab5 7399c2 84a6ce 94b2d8 577ba8 688bb4 799bc0 8aaacc 9bb9d7 5c80a8 6c93b5 7da3c1 8cadcf 9dbedd 668bb1 769fc2 87add2 98bcdd aba7e0",
    "6089ae 7099b8 809fc2 90afcb 9fbdd4 668fb3 79a0c0 89afcc 99bfd8 a8cbdd 7199ba 81a7cb 91b3d4 a1c4e0 b0cde7 7c9fbf 8db0ce 9dc0d8 adc8e2 bdd8ed",
    "6488aa 748fae 829fc1 91aacf 9fb4d6 698baf 799cb9 89abc5 99b9d0 a8c4da 708dad 80a0bc 91b0ce a1bdd7 b0cadd 7794ae 879fb9 96b1cd a5c0dc b4cbe3",
    "547ca6 648cb3 749abf 84a7c9 94b3d2 5c82a6 6b92b2 7ba2c2 8bb2d0 9bc2dd 6285aa 739cb8 84aac6 95bfd7 a6cde4 698fae 7aa0bc 8bb0cd 9bc1da aacbe2",
    "567fa8 688fb6 799ec4 8aafd0 9bbdde 5e86ad 6f96bc 809fc7 91b0d2 a1c1de 658cae 779dbd 87aaca 97b9d8 a7c7e2 6e97b8 7fa7c8 90b4d7 a2c5e0 b2cee9",
    "678ba5 7799ad 879fb5 92afc0 9fbbcb 708fad 809bb5 90abc2 9fb5d0 afc3d8 778fab 859fb9 94b0c6 a4c0d4 b3cce0 809eb8 90adc8 a0b9d6 b0cbdd c0d6e5",
    "6385a8 728eae 8299b8 91a5c2 a1b1cb 68869e 798fae 899fc0 99b0cb a8c0d7 6b88a5 7b9bb4 8aa9c4 99b8d5 a8c5df 718da7 829fb9 92aecf a2badc b2cde7",
    "6d91b2 7b9bbb 8aa6c3 99b1d0 a8bed8 7292b3 829fc0 92afd0 a2bfd8 b1cde3 768fb0 859fc1 95b4d1 a4c5e1 b3d2eb 7d9ebc 8dadc8 9dbbd8 adc9e2 bbd7ed",
    "5479a5 6389b1 7399bd 83a8c8 93b5d1 5b7ea7 6b8fb4 7b9fc0 8cafd0 9cbfda 6081a5 7196b6 829fc4 92b3d0 a2c5df 688eae 79a1bc 8badc9 9bbdde abd4e8",
    "557da7 648db4 749bc1 84a9ce 94b7d7 5d85ad 6e96b8 7fa6c4 90b4d0 9fc4dd 6387ae 759fc1 86afd0 97bfdd a8cfe6 6d95b8 7fabcb 90bcdb a1c9e6 b2d6ed",
    "668eae 739ab8 82a6c1 91b1ca a0bdd3 6c92b0 7ba0b9 8aaec3 9bbacd abc7d6 7397b2 84a3bc 94b1c6 9fc1d1 afcce0 7a9db5 8aacc2 9abbd2 adc8dc bdd4e7",
    "5479a5 6389b1 7399bd 83a8c8 93b5d1 5b7ea7 6b8fb4 7b9fc0 8cafd0 9cbfda 6081a5 7196b6 829fc4 92b3d0 a2c5df 688eae 79a1bc 8badc9 9bbdde abd4e8",
)

BLOOM_SCALE = 4
BLOOM_RADII = (2, 6, 18)
BLOOM_GAINS = (0.24, 0.20, 0.15)
BLOOM_THRESHOLD = 0.34
BLOOM_CEILING = 1.0
BLOOM_TINT = (0.94, 0.80, 1.0)

NONE_M, PETAL_M, POLLEN_M, STEM_M, LEAF_M, SPARK_M = range(6)
WORDS = {
    PETAL_M: "opaltulippetalbloom",
    POLLEN_M: "pollen",
    STEM_M: "stem",
    LEAF_M: "leaf",
    SPARK_M: "*+\u00b7",
}
EDGE_CHARS = "/\\|_-=()[]<>^v~'`\",.:;+*LJTYV7rjilcoxzbdpq"
LUMA = np.array([0.30, 0.59, 0.11], np.float32)
SHINE, ALPHA, OPAL, LINE, ALONG = 3, 4, 5, 6, 7
CHANNELS = 8
TAU = 2 * math.pi


def tone(color) -> np.ndarray:
    return np.array(color, np.float32) / 255.0


def smoothstep(low, high, value):
    t = np.clip((value - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mix(first, second, amount) -> np.ndarray:
    amount = np.asarray(amount, np.float32)
    return first + (second - first) * amount[..., None]


def progress(times, seconds: float) -> float:
    return float(np.clip((seconds - times[0]) / (times[1] - times[0]), 0.0, 1.0))


def rotation(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def spline(points, t: np.ndarray) -> np.ndarray:
    points = np.asarray(points, np.float32)
    padded = np.concatenate([2 * points[:1] - points[1:2], points, 2 * points[-1:] - points[-2:-1]])
    place = np.clip(t, 0.0, 1.0) * (len(points) - 1)
    index = np.minimum(place.astype(np.int64), len(points) - 2)
    f = (place - index).astype(np.float32).reshape(-1, *[1] * (points.ndim - 1))
    a, b, c, d = (padded[index + k] for k in range(4))
    return 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2 + (3 * b - a - 3 * c + d) * f ** 3)


def patch(rows, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return spline(np.stack([spline(row, 0.5 + 0.5 * v) for row in rows]), u)


def color_surface(text: str, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    table = np.array([tone(tuple(bytes.fromhex(word))) for word in text.split()]).reshape(4, 5, 3)
    return np.clip(spline(np.stack([spline(row, 0.5 + 0.5 * v) for row in table]), u), 0, 1)


def sideways(line: np.ndarray) -> np.ndarray:
    along = np.gradient(line, axis=0)
    side = np.stack([-along[:, 1], along[:, 0]], -1)
    return side / np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-6)


def box_blur(image: np.ndarray, radius: int, axis: int) -> np.ndarray:
    pad = [(0, 0)] * image.ndim
    pad[axis] = (radius + 1, radius)
    total = np.cumsum(np.pad(image, pad), axis=axis, dtype=np.float32)
    size, width = image.shape[axis], 2 * radius + 1
    high = np.take(total, np.arange(width, width + size), axis=axis)
    return ((high - np.take(total, np.arange(size), axis=axis)) / width).astype(np.float32)


def soft_blur(image: np.ndarray, radius: int) -> np.ndarray:
    for _ in range(3):
        image = box_blur(box_blur(image, radius, 0), radius, 1)
    return image


def streaks(v: np.ndarray, u: np.ndarray, spacing: float, rng: np.random.Generator) -> np.ndarray:
    count = math.ceil(2 / spacing) + 4
    levels = (rng.uniform(0.25, 1, (2, count)) * np.sign(rng.uniform(-1, 1, count))).astype(np.float32)
    place = (v + 1) / spacing + 1 + 0.35 * np.sin(2.6 * u + rng.uniform(0, TAU))
    index = np.clip(place.astype(np.int64), 0, count - 2)
    f = smoothstep(0, 1, place - index)
    first, second = (row[index] + (row[index + 1] - row[index]) * f for row in levels)
    return first + (second - first) * smoothstep(0.2, 0.9, u)


class Sprite:
    def __init__(self, image: np.ndarray, kind: np.ndarray, low, detail: float):
        self.height, self.width = kind.shape
        self.image = image.reshape(-1, CHANNELS)
        self.kind = kind.reshape(-1)
        solid = self.image[:, ALPHA] > 0
        self.seen = solid.copy()
        self.seen[:-self.width - 1] |= solid[self.width + 1:]
        self.low = np.asarray(low, np.float32)
        self.high = self.low + np.array([self.width, self.height]) / detail
        self.detail = detail


class Parts:
    def __init__(self):
        self.items = []

    def add(self, position, color, shine, opal, line, along, kind: int, alpha=1.0) -> None:
        position = position.astype(np.float32)
        layer = np.empty((*position.shape[:-1], CHANNELS), np.float32)
        layer[..., :3] = color
        for channel, value in ((SHINE, shine), (ALPHA, alpha), (OPAL, opal * alpha), (LINE, line), (ALONG, along * alpha)):
            layer[..., channel] = value
        self.items.append((position.reshape(-1, 2), layer.reshape(-1, CHANNELS), np.full(position.size // 2, kind, np.uint8)))

    def sprite(self, detail: float, shadow: float) -> Sprite:
        position, layer, kind = (np.concatenate(part) for part in zip(*self.items))
        low = np.floor(position.min(axis=0) - 10)
        size = np.ceil((position.max(axis=0) + 10 - low) * detail).astype(np.int64)
        fine = size * SUPERSAMPLE
        cell = ((position - low) * detail * SUPERSAMPLE).astype(np.int64)
        flat = cell[:, 1] * fine[0] + cell[:, 0]
        image = np.zeros((fine[0] * fine[1], CHANNELS), np.float32)
        image[flat] = layer
        kinds = np.zeros(fine[0] * fine[1], np.uint8)
        kinds[flat] = kind
        image = image.reshape(size[1], SUPERSAMPLE, size[0], SUPERSAMPLE, CHANNELS).mean(axis=(1, 3))
        kinds = kinds.reshape(size[1], SUPERSAMPLE, size[0], SUPERSAMPLE).max(axis=(1, 3))
        near = soft_blur(image[..., [OPAL, ALONG, ALPHA]], max(1, round(2.4 * detail)))
        extra = (1 - image[..., ALPHA]) * near[..., 2] * shadow
        image[..., [OPAL, ALONG]] += extra[..., None] * near[..., :2] / np.maximum(near[..., 2:], 1e-3)
        image[..., ALPHA] += extra
        return Sprite(image, kinds, low, detail)


def mesh_axes(rows, density: float) -> tuple[np.ndarray, np.ndarray]:
    rough = patch(rows, np.linspace(0, 1, 60), np.linspace(-1, 1, 60))
    down, across = (np.linalg.norm(np.diff(rough, axis=axis), axis=2).max() * 59 * density for axis in (0, 1))
    return (np.linspace(0, 1, math.ceil(down) + 8, dtype=np.float32),
            np.linspace(-1, 1, math.ceil(across) + 8, dtype=np.float32))


def build_petal(rows, colors: str, origin, rng: np.random.Generator, detail: float, kind: int = PETAL_M) -> Sprite:
    along, across = mesh_axes(rows, 1.15 * detail * SUPERSAMPLE)
    place = patch(rows, along, across)
    u, v = np.meshgrid(along, across, indexing="ij")
    length = np.linalg.norm(np.gradient(place, axis=0), axis=2).sum(axis=0)
    ruffle = sum(np.sin(f * across + p) for f, p in zip((7.0, 12.0, 19.0), rng.uniform(0, TAU, 3))) / 2
    lift = np.gradient(place, axis=0) / np.maximum(np.linalg.norm(np.gradient(place, axis=0), axis=2, keepdims=True), 1e-6)
    place = place + lift * (RUFFLE * min(1.0, float(np.median(length)) / 80) * ruffle * u ** 6)[..., None]
    half = 0.5 * np.linalg.norm(np.gradient(place, axis=1), axis=2).sum(axis=1)
    wide = 100.0 / max(float(np.median(half)), 12.0)
    fold = streaks(v, u, min(0.7, VEINS * wide), rng)
    fine = streaks(v, u, min(0.5, FINE_VEINS * wide), rng)
    spread = smoothstep(0.05, 0.30, u)
    bright, dark = (np.clip(side * fine, 0, 1) ** 1.5 * spread for side in (1, -1))
    color = color_surface(colors, along, across)
    color = color * (1 + VEIN_FOLD * fold * spread + VEIN_LIGHT * bright - VEIN_DARK * dark)[..., None]
    color = color + 0.10 * bright[..., None] * color.mean(axis=2, keepdims=True)
    wave = 0.5 + 0.5 * np.sin(5.3 * v + rng.uniform(0, TAU)) * np.sin(3.1 * v + 2.2 * u + rng.uniform(0, TAU))
    width = RIM_WIDTH[0] + (RIM_WIDTH[1] - RIM_WIDTH[0]) * wave ** 2
    inset = (1 - u) * length[None] / width
    top = smoothstep(1.0, 0.35, inset)
    side = smoothstep(1.0, 0.35, (1 - np.abs(v)) * half[:, None] / RIM_WIDTH[0]) * smoothstep(0.1, 0.45, u)
    rim = np.maximum(top, 0.75 * side)
    shine = RIM_LIGHT * rim * (0.30 + 0.85 * np.sqrt(color.max(axis=2)))
    color = color * (1 - 0.16 * smoothstep(5.0, 2.0, inset) * (1 - rim))[..., None]
    opal = OPAL_SPREAD[0] * u + OPAL_SPREAD[1] * v + OPAL_SPREAD[2] * fold + rng.random()
    fade = smoothstep(*STEM_FADE, place[..., 1]) if kind == LEAF_M else 1.0
    if kind == LEAF_M:
        color, shine, rim, bright = color * fade[..., None], shine * fade, rim * fade, bright * fade
    parts = Parts()
    parts.add(place - np.asarray(origin, np.float32), color, shine, opal, np.maximum(rim, 1.2 * bright), u, kind, fade)
    return parts.sprite(detail, SHADOW)


def tube(points, size, t: np.ndarray, v: np.ndarray) -> np.ndarray:
    line = spline(points, t)
    return line[:, None] - sideways(line)[:, None] * (size[:, None] * v)[..., None]


def build_stem(points, width: float, rng: np.random.Generator, detail: float) -> Sprite:
    density = 1.15 * detail * SUPERSAMPLE
    t = np.linspace(0, 1, math.ceil(800 * density), dtype=np.float32)
    v = np.linspace(-1, 1, math.ceil(2.4 * width * density), dtype=np.float32)
    place = tube(points, width * (0.88 + 0.28 * smoothstep(0.06, 0.0, t) + 0.12 * smoothstep(0.4, 0.1, t)), t, v)
    u = np.broadcast_to((1 - t)[:, None], place.shape[:2])
    grain = streaks(np.broadcast_to(v, u.shape), u, 0.24, rng)
    lit = np.clip(0.18 + 0.55 * np.exp(-((v + 0.25) / 0.42) ** 2) + 0.20 * grain, 0, 1)
    lit = lit * (0.35 + 0.65 * np.sqrt(np.clip(1 - v ** 2, 0, 1)))
    color = mix(tone(STEM_DARK), tone(STEM_BODY), smoothstep(0.0, 0.5, lit))
    color = mix(color, tone(STEM_SHINE), smoothstep(0.45, 1.0, lit))
    color = mix(color, tone(STEM_NECK) * (0.35 + 0.75 * lit[..., None]), 0.85 * np.broadcast_to(smoothstep(0.07, 0.0, t)[:, None], u.shape))
    edge = np.broadcast_to(smoothstep(0.72, 0.95, v) + 0.5 * smoothstep(0.80, 0.97, -v), u.shape)
    fade = smoothstep(*STEM_FADE, place[..., 1])
    color = mix(color, tone(STEM_RIM), 0.70 * edge) * fade[..., None]
    parts = Parts()
    parts.add(place, color, 0.0, 0.0, (edge + 0.5 * np.clip(grain, 0, 1)) * fade, u, STEM_M, fade)
    return parts.sprite(detail, 0.4)


def build_stamens(origin, detail: float) -> Sprite:
    parts = Parts()
    density = 1.15 * detail * SUPERSAMPLE
    for points, width, dark, light in STAMENS:
        t = np.linspace(0, 1, math.ceil(70 * density), dtype=np.float32)
        v = np.linspace(-1, 1, math.ceil(2.4 * width * density), dtype=np.float32)
        cap = min(0.6, width / math.dist(points[0], points[-1]))
        size = width * np.sqrt(np.clip(1 - np.clip((t - 1 + cap) / cap, 0, 1) ** 2, 0.004, 1)) * (0.80 + 0.20 * smoothstep(0.3, 0.8, t))
        shade = 0.25 + 0.75 * np.exp(-((v + 0.3) / 0.5) ** 2) * (0.35 + 0.65 * t[:, None])
        shade = np.clip(shade * (0.5 + 0.5 * np.sqrt(np.clip(1 - v ** 2, 0, 1))), 0, 1)
        parts.add(tube(points, size, t, v) - np.asarray(origin, np.float32), mix(tone(dark), tone(light), shade),
                  0.35 * smoothstep(0.75, 1.0, shade), 0.0, shade, t[:, None], POLLEN_M)
    return parts.sprite(detail, SHADOW)


def opal_palette(turn: float) -> tuple[np.ndarray, np.ndarray]:
    colors = np.stack([tone(color) for color in OPAL_COLORS])
    colors = colors / (colors @ LUMA)[:, None]
    step = np.arange(256) / 256
    spot = (step - OPAL_TURNS * turn) % 1.0 * len(colors)
    index = spot.astype(np.int64) % len(colors)
    tint = mix(colors[index], colors[(index + 1) % len(colors)], smoothstep(0, 1, spot % 1.0))
    wave = 0.5 + 0.5 * np.cos(TAU * (step - 2 * OPAL_TURNS * turn))
    return tint.astype(np.float32), (1 + OPAL_SHEEN * wave ** OPAL_SHEEN_SHARPNESS).astype(np.float32)


class Petal:
    def __init__(self, rows, colors: str, base, axis, start: float, rng: np.random.Generator, detail: float):
        self.sprite = build_petal(rows, colors, base, rng, detail)
        middle = np.mean(rows[-1], axis=0) - np.asarray(base)
        self.angle = math.atan2(middle[1], middle[0])
        away = (math.atan2(axis[1], axis[0]) - self.angle + math.pi) % TAU - math.pi
        self.closed = float(np.clip(CLOSED_TURN * away, -CLOSED_LIMIT, CLOSED_LIMIT))
        self.short = CLOSED_LENGTH * (0.35 + 0.65 * math.exp(-max(0.0, abs(away) - 1.2)))
        self.start = start + math.dist(np.mean(rows[0], axis=0), base) / DETACHED_SPEED
        self.phase = rng.uniform(0, TAU)

    def grown(self, seconds: float) -> float:
        return progress((self.start, self.start + PETAL_SECONDS), seconds)

    def matrix(self, grown: float, phase: float) -> np.ndarray:
        opened = 1 - (1 - float(smoothstep(0.12, 1.0, grown))) ** 1.7
        breath = math.sin(phase + self.phase)
        turn = self.closed * (1 - opened) + math.radians(BREATH_TURN) * breath * opened
        wide = CLOSED_WIDTH + (1 - CLOSED_WIDTH) * opened + BREATH_SIZE * breath
        long = self.short + (1 - self.short) * opened + 0.5 * BREATH_SIZE * math.sin(phase + self.phase + 1.2)
        return rotation(self.angle + turn) @ np.diag([long, wide]) @ rotation(-self.angle)


class Scene:
    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self.k = width / (FRAME_WIDTH * VIEW_WIDTH)
        self.shift = np.array([width / 2, height / 2], np.float32) - np.array(CAMERA_CENTER, np.float32) * self.k
        detail = self.k * SPRITE_DETAIL
        self.stems = [(build_stem(points, size, np.random.default_rng((SEED, i)), detail), FLOWERS[flower][2] - STEM_LEAD)
                      for i, (points, size, flower) in enumerate(STEMS)]
        self.leaf = build_petal(LEAF, LEAF_COLORS, (0, 0), np.random.default_rng((SEED, 50)), detail, LEAF_M)
        self.flowers, number = [], 0
        for base, axis, start, petals in FLOWERS:
            group = []
            for i, rows in enumerate(petals):
                rng = np.random.default_rng((SEED, 100 + number))
                begin = start + PETAL_STAGGER * i / (len(petals) - 1)
                group.append(Petal(rows, PETAL_COLORS[number], base, axis, begin, rng, detail))
                number += 1
            self.flowers.append(group)
        self.stamens = build_stamens(FLOWERS[STAMEN_FLOWER][0], detail)
        self._build_sparkles(np.random.default_rng((SEED, 10)))

    def _build_sparkles(self, rng: np.random.Generator) -> None:
        count = SPARKLES + AIR_SPARKLES
        self.sparkle_flower = np.arange(count) % len(FLOWERS)
        self.sparkle_offset = np.zeros((count, 2))
        for number, owner in enumerate(self.sparkle_flower):
            base, _, _, petals = FLOWERS[owner]
            rows = petals[rng.integers(len(petals))]
            u = rng.choice([1.0, rng.uniform(0.45, 0.95)]) if number < SPARKLES else 1.0
            spot = patch(rows, np.array([u]), np.array([rng.uniform(-0.9, 0.9)]))[0, 0] - np.array(base)
            if number >= SPARKLES:
                spot = spot * rng.uniform(1.12, 1.5) + rng.normal(0, 14, 2)
            self.sparkle_offset[number] = spot
        self.sparkle_phase = rng.random(count)
        self.sparkle_rate = rng.integers(*SPARKLE_RATE, count)
        self.sparkle_reach = SPARKLE_REACH[0] + (SPARKLE_REACH[1] - SPARKLE_REACH[0]) * rng.random(count) ** 1.8
        self.sparkle_start = rng.uniform(*SPARKLE_TIMES, count)
        self.sparkle_color = np.stack([tone(color) for color in SPARKLE_COLORS])[rng.integers(0, len(SPARKLE_COLORS), count)]

    def stamp(self, sprite: Sprite, place, matrix=None, bend=None, fill=None, boost: float = 1.0) -> None:
        matrix = np.eye(2) if matrix is None else matrix
        corners = np.array([[x, y] for x in (sprite.low[0], sprite.high[0]) for y in (sprite.low[1], sprite.high[1])])
        turned = corners @ matrix.T
        slack = np.array([24.0 if bend else 1.0, 1.0])
        origin = np.asarray(place, np.float32) * self.k + self.shift
        low = np.floor(origin + (turned.min(axis=0) - slack) * self.k).astype(np.int64)
        high = np.ceil(origin + (turned.max(axis=0) + slack) * self.k).astype(np.int64)
        left, top = max(0, low[0]), max(0, low[1])
        right, bottom = min(self.width, high[0]), min(self.height, high[1])
        if left >= right or top >= bottom:
            return
        x = ((np.arange(left, right) + 0.5 - origin[0]) / self.k).astype(np.float32)[None]
        y = ((np.arange(top, bottom) + 0.5 - origin[1]) / self.k).astype(np.float32)[:, None]
        if bend:
            x = x - bend(y)
        back = np.linalg.inv(matrix).astype(np.float32)
        sx = (back[0, 0] * x + back[0, 1] * y - sprite.low[0]) * sprite.detail - 0.5
        sy = (back[1, 0] * x + back[1, 1] * y - sprite.low[1]) * sprite.detail - 0.5
        inside = np.flatnonzero((sx >= 0) & (sy >= 0) & (sx < sprite.width - 1) & (sy < sprite.height - 1))
        sx, sy = sx.ravel()[inside], sy.ravel()[inside]
        ix, iy = sx.astype(np.int64), sy.astype(np.int64)
        base = iy * sprite.width + ix
        seen = sprite.seen.take(base)
        base, inside = base[seen], inside[seen]
        if not len(base):
            return
        fx, fy = (sx - ix)[seen, None].astype(np.float32), (sy - iy)[seen, None].astype(np.float32)
        image = sprite.image
        value = image.take(base, axis=0)
        value += (image.take(base + 1, axis=0) - value) * fx
        lower = image.take(base + sprite.width, axis=0)
        lower += (image.take(base + sprite.width + 1, axis=0) - lower) * fx
        value += (lower - value) * fy
        kind = sprite.kind[base + (fx[:, 0] > 0.5) + sprite.width * (fy[:, 0] > 0.5)]
        columns = right - left
        self._blend(value, kind, (inside // columns + top) * self.width + inside % columns + left, fill, boost)

    def _blend(self, value: np.ndarray, kind: np.ndarray, target: np.ndarray, fill, boost: float) -> None:
        alpha = value[:, ALPHA]
        under = np.maximum(alpha, 1e-3)
        color, along = value[:, :3], value[:, ALONG] / under
        if kind.max() == PETAL_M:
            place = ((value[:, OPAL] / under) % 1.0 * 256).astype(np.int64) % 256
            tinted = (color @ LUMA)[:, None] * self.tint.take(place, axis=0)
            color = mix(color, tinted, OPAL_SHARE * smoothstep(0.12, 0.5, along))
            color = color * (1 + (self.sheen.take(place) - 1) * smoothstep(0.1, 0.4, along))[:, None]
        color = boost * color + value[:, SHINE, None] * tone(RIM_COLOR)
        shown = kind > 0
        if fill:
            drawn, filled = fill
            body = smoothstep(filled, filled - 0.16, along)
            line = smoothstep(drawn, drawn - 0.06, along) * (1 - body) * np.minimum(value[:, LINE], 1.0)
            head = np.exp(-((along - drawn + 0.05) / 0.045) ** 2) + 0.7 * np.exp(-((along - filled + 0.10) / 0.05) ** 2)
            glow = LINE_LIGHT * line + HEAD_LIGHT * head * np.minimum(value[:, LINE] + 0.25 * alpha, 1.0)
            color = color * body[:, None] + glow[:, None] * tone(LINE_COLOR)
            alpha = alpha * np.maximum(body, 0.55 * line)
            shown = shown & (np.maximum(body, line) > 0.25)
        result = self.image.take(target, axis=0)
        result *= 1 - alpha[:, None]
        result += color
        self.image[target] = result
        self.kind[target[shown]] = kind[shown]

    def render(self, seconds: float) -> tuple[np.ndarray, np.ndarray, float, float]:
        turn = ((seconds - INTRO_SECONDS) / LOOP_SECONDS) % 1.0
        phase = TAU * turn
        self.image = np.zeros((self.width * self.height, 3), np.float32)
        self.kind = np.zeros(self.width * self.height, np.uint8)
        self.tint, self.sheen = opal_palette(turn)
        wind = SWAY * (math.sin(phase) + 0.30 * math.sin(2 * phase + 0.8))

        def lean(y):
            return wind * np.clip((GROUND - y) / SWAY_HEIGHT, 0, None) ** 1.5

        for stem, start in self.stems[:3]:
            self._grow(stem, (start, start + STEM_SECONDS), seconds, lean)
        self._grow(self.leaf, LEAF_TIMES, seconds, lean)
        stem, start = self.stems[3]
        self._grow(stem, (start, start + STEM_SECONDS), seconds, lean)
        share, self.poses = [], []
        for owner, ((base, *_), petals) in enumerate(zip(FLOWERS, self.flowers)):
            pose = rotation(math.radians(NOD) * math.sin(phase + 1.3 * owner + 0.6) + 0.004 * wind)
            place = np.array([base[0] + lean(base[1]), base[1]])
            self.poses.append((pose, place))
            for layer, petal in enumerate(petals):
                if (owner, layer) == (STAMEN_FLOWER, STAMEN_LAYER):
                    self._stamens(seconds, pose, place)
                grown = petal.grown(seconds)
                share.append(grown)
                if grown <= 0:
                    continue
                fill = None if grown >= 1 else tuple(1.22 * progress(times, grown) for times in (LINE_SHARE, FILL_SHARE))
                flash = 1 + BLOOM_FLASH * math.sin(math.pi * grown)
                self.stamp(petal.sprite, place, pose @ petal.matrix(grown, phase), fill=fill, boost=flash)
        if seconds >= INTRO_SECONDS:
            self._sweep(turn)
        self._sparkle(seconds, turn)
        return self.image.reshape(self.height, self.width, 3), self.kind.reshape(self.height, self.width), float(np.mean(share)), turn

    def _grow(self, sprite: Sprite, times, seconds: float, lean) -> None:
        grown = progress(times, seconds)
        if grown > 0:
            self.stamp(sprite, (0, 0), bend=lean, fill=None if grown >= 1 else (0.12 + 1.03 * grown, 1.30 * grown - 0.05))

    def _stamens(self, seconds: float, pose: np.ndarray, place: np.ndarray) -> None:
        start = FLOWERS[STAMEN_FLOWER][2] + 0.6
        grown = float(smoothstep(start, start + 1.1, seconds))
        if grown > 0:
            self.stamp(self.stamens, place, pose * (0.5 + 0.5 * grown), fill=None if grown >= 1 else (1.2 * grown, 1.4 * grown - 0.1))

    def _sweep(self, turn: float) -> None:
        for begin, end in SWEEP_TIMES:
            age = (turn - begin) / (end - begin)
            if not 0 <= age <= 1:
                continue
            x = ((np.arange(self.width) + 0.5 - self.shift[0]) / self.k).astype(np.float32)[None]
            y = ((np.arange(self.height) + 0.5 - self.shift[1]) / self.k).astype(np.float32)[:, None]
            line = x + SWEEP_SLANT * (y - CAMERA_CENTER[1]) - (-260 + 1060 * age)
            band = np.exp(-(line / SWEEP_WIDTH) ** 2) + 0.35 * np.exp(-((line + 2.6 * SWEEP_WIDTH) / (0.4 * SWEEP_WIDTH)) ** 2)
            band = np.where(self.kind > NONE_M, band.ravel(), 0).astype(np.float32)
            lit = np.flatnonzero(band > 0.01)
            part = self.image[lit]
            band = band[lit, None]
            self.image[lit] = part * (1 + SWEEP_GAIN * band) + SWEEP_LIGHT * band * part.max(axis=1, keepdims=True) ** 0.5 * tone(SWEEP_COLOR)

    def _sparkle(self, seconds: float, turn: float) -> None:
        pulse = (0.5 + 0.5 * np.cos(TAU * (self.sparkle_rate * turn + self.sparkle_phase))) ** SPARKLE_SHARPNESS
        pulse = pulse * smoothstep(self.sparkle_start, self.sparkle_start + 0.3, seconds)
        for i in np.flatnonzero(pulse > 0.03):
            pose, place = self.poses[self.sparkle_flower[i]]
            x, y = (pose @ self.sparkle_offset[i] + place) * self.k + self.shift
            light = float(pulse[i])
            arm = self.sparkle_reach[i] * self.k * (0.45 + 0.55 * light)
            reach = math.ceil(1.5 * arm)
            left, right = max(0, int(x) - reach), min(self.width, int(x) + reach + 1)
            top, bottom = max(0, int(y) - reach), min(self.height, int(y) + reach + 1)
            if left >= right or top >= bottom:
                continue
            dx = np.abs(np.arange(left, right) + 0.5 - x)[None]
            dy = np.abs(np.arange(top, bottom) + 0.5 - y)[:, None]
            thin = max(0.6, SPARKLE_WIDTH * self.k)
            star = np.exp(-(dy / thin) ** 2 - (dx / (0.55 * arm)) ** 2) + np.exp(-(dx / thin) ** 2 - (dy / (0.55 * arm)) ** 2)
            star += 0.8 * np.exp(-(dx ** 2 + dy ** 2) / (2.2 * self.k) ** 2)
            star = (SPARKLE_LIGHT * light * star).ravel().astype(np.float32)
            target = (np.arange(top, bottom)[:, None] * self.width + np.arange(left, right)).ravel()
            self.image[target] += star[:, None] * self.sparkle_color[i]
            self.kind[target[star > 0.35]] = SPARK_M


def load_font(size: int, bold: bool = False) -> pygame.font.Font:
    return pygame.font.Font(pygame.font.match_font(FONT_NAMES, bold=bold), size)


class Painter:
    def __init__(self, width: int, height: int):
        self.size = (width, height)
        self.k = width / WIDTH
        self.canvas = pygame.Surface(self.size, 0, 32)
        size = max(5, round(CHAR_SIZE * self.k))
        font = load_font(size, BOLD)
        self.cell_w = font.size("0")[0]
        self.cell_h = max(1, round(size * LINE_HEIGHT))
        self.cols, self.rows = width // self.cell_w, height // self.cell_h
        self.grid_size = (self.cols * self.cell_w, self.rows * self.cell_h)
        self.hud_font = load_font(max(11, round(HUD_SIZE * self.k)))
        self.sample = (self.cols * CELL_SAMPLES[0], self.rows * CELL_SAMPLES[1])
        self.scene = Scene(self.sample[0], round(self.sample[0] * self.grid_size[1] / self.grid_size[0]))
        self._build_atlas(font)
        self._build_letters()
        self._build_bloom()

    def _build_atlas(self, font: pygame.font.Font) -> None:
        self.chars = sorted(set(" " + "".join(WORDS.values()) + EDGE_CHARS))
        self.blank = self.chars.index(" ")
        self.atlas = np.zeros((len(self.chars), self.cell_w, self.cell_h), np.uint32)
        shapes = np.zeros((len(self.chars), CELL_SAMPLES[0] * CELL_SAMPLES[1]), np.float32)
        for i, char in enumerate(self.chars):
            cell = pygame.Surface((self.cell_w, self.cell_h), 0, 32)
            glyph = font.render(char, True, (255, 255, 255))
            cell.blit(glyph, (0, (self.cell_h - glyph.get_height()) // 2))
            self.atlas[i] = pygame.surfarray.array3d(cell)[:, :, 0].astype(np.uint32) * 0x010101
            small = pygame.transform.smoothscale(cell, CELL_SAMPLES)
            shapes[i] = pygame.surfarray.array3d(small)[:, :, 0].T.ravel() / 255.0
        self.edge_codes = np.array([self.chars.index(char) for char in dict.fromkeys(EDGE_CHARS)])
        shapes = shapes[self.edge_codes]
        shapes = shapes - shapes.mean(axis=1, keepdims=True)
        self.edge_shapes = (shapes / np.maximum(np.linalg.norm(shapes, axis=1, keepdims=True), 1e-6)).T

    def _build_letters(self) -> None:
        row, col = np.mgrid[0:self.rows, 0:self.cols]
        self.letters = np.full((SPARK_M + 1, self.rows, self.cols), self.blank, np.int64)
        for kind, word in WORDS.items():
            codes = np.array([self.chars.index(char) for char in word])
            self.letters[kind] = codes[(col + 5 * row) % len(word)]

    def _build_bloom(self) -> None:
        self.shrink = max(1, round(BLOOM_SCALE * self.scene.width / WIDTH))
        self.small = tuple(math.ceil(side / self.shrink) for side in (self.scene.height, self.scene.width))
        self.lerp = []
        for full, small in zip((self.scene.height, self.scene.width), self.small):
            place = np.clip((np.arange(full) + 0.5) / self.shrink - 0.5, 0, small - 1)
            low = np.minimum(place.astype(np.int64), small - 2)
            self.lerp.append((low, (place - low).astype(np.float32)))

    def _bloom(self, image: np.ndarray, breath: float) -> np.ndarray:
        rows, cols = self.small
        padded = np.zeros((rows * self.shrink, cols * self.shrink, 3), np.float32)
        padded[:image.shape[0], :image.shape[1]] = np.minimum(image, BLOOM_CEILING)
        small = padded.reshape(rows, self.shrink, cols, self.shrink, 3).mean(axis=(1, 3))
        peak = small.max(axis=2, keepdims=True)
        bright = small * np.clip((peak - BLOOM_THRESHOLD) / (1 - BLOOM_THRESHOLD), 0, 1)
        glow = sum(gain * soft_blur(bright, max(1, round(radius * self.scene.width / WIDTH * BLOOM_SCALE / self.shrink))) for radius, gain in zip(BLOOM_RADII, BLOOM_GAINS))
        glow = np.maximum(glow * np.array(BLOOM_TINT, np.float32) * breath - 0.003, 0)
        (low, part), (left, share) = self.lerp
        glow = glow[low] * (1 - part)[:, None, None] + glow[low + 1] * part[:, None, None]
        return glow[:, left] * (1 - share)[None, :, None] + glow[:, left + 1] * share[None, :, None]

    def _cells(self, image: np.ndarray, kind: np.ndarray):
        across, down = CELL_SAMPLES
        if image.shape[:2] != self.sample[::-1]:
            surface = pygame.surfarray.make_surface((np.clip(image, 0, 1) * 255).astype(np.uint8).transpose(1, 0, 2))
            surface = pygame.transform.smoothscale(surface, self.sample)
            image = pygame.surfarray.array3d(surface).transpose(1, 0, 2).astype(np.float32) / 255.0
        blocks = image.reshape(self.rows, down, self.cols, across, 3).transpose(0, 2, 1, 3, 4)
        row = ((np.arange(self.sample[1]) + 0.5) * kind.shape[0] / self.sample[1]).astype(np.int64)
        col = ((np.arange(self.sample[0]) + 0.5) * kind.shape[1] / self.sample[0]).astype(np.int64)
        kind = kind[row[:, None], col].reshape(self.rows, down, self.cols, across).max(axis=(1, 3))
        return blocks.reshape(self.rows, self.cols, down * across, 3), kind

    def _characters(self, blocks: np.ndarray, kind: np.ndarray):
        color = blocks.mean(axis=2)
        char = np.take_along_axis(self.letters, kind[None].astype(np.int64), axis=0)[0]
        char[color.max(axis=2) < DARKEST_LETTER] = self.blank
        level = np.maximum(color @ LUMA, 1e-4)
        around = box_blur(box_blur(level, 1, 0), 1, 1)
        color = color * np.clip(1 + SHARPNESS * (1 - around / level), 0.65, 1.5)[..., None]
        front = self._expose(color)
        back = front * CELL_FILL
        light = blocks @ LUMA
        low, high = light.min(axis=2), light.max(axis=2)
        edge = np.flatnonzero(((high - low) > np.maximum(EDGE_CONTRAST, EDGE_SHARE * high)).ravel())
        block, light = blocks.reshape(-1, *blocks.shape[2:])[edge], light.reshape(-1, light.shape[2])[edge]
        low, high = low.ravel()[edge, None], high.ravel()[edge, None]
        share = (light - low) / (high - low)
        match = (share - share.mean(axis=1, keepdims=True)) @ self.edge_shapes
        star = kind.ravel()[edge] == SPARK_M
        char.reshape(-1)[edge] = np.where(star, char.ravel()[edge], self.edge_codes[np.argmax(match, axis=1)])
        bright = (block * (share ** 2)[..., None]).sum(axis=1) / (share ** 2).sum(axis=1, keepdims=True)
        dark = (block * ((1 - share) ** 2)[..., None]).sum(axis=1) / ((1 - share) ** 2).sum(axis=1, keepdims=True)
        front.reshape(-1, 3)[edge] = self._expose(bright * EDGE_LIGHT)
        back.reshape(-1, 3)[edge] = self._expose(dark + (block.mean(axis=1) - dark) * EDGE_FILL) * CELL_FILL
        return char, front, back

    @staticmethod
    def _expose(color: np.ndarray) -> np.ndarray:
        color = color * BRIGHTNESS
        peak = np.maximum(color.max(axis=-1, keepdims=True), 1e-6)
        shown = np.where(peak > 0.75, 1 - 0.25 * np.exp(-(np.maximum(peak, 0.75) - 0.75) / 0.25), peak)
        soft = np.where(color > 0.75, 1 - 0.25 * np.exp(-(np.maximum(color, 0.75) - 0.75) / 0.25), color)
        return 0.5 * (color * (shown / peak) + soft)

    def _layer(self, color: np.ndarray) -> pygame.Surface:
        pixels = (np.clip(color, 0, 1) * 255 + 0.5).astype(np.uint8).transpose(1, 0, 2)
        return pygame.transform.scale(pygame.surfarray.make_surface(pixels), self.grid_size).convert(self.canvas)

    def draw(self, seconds: float) -> pygame.Surface:
        image, kind, bloom_share, opal = self.scene.render(seconds)
        glow = self._bloom(image, 1 + 0.5 * GLOW_BREATH * math.sin(TAU * (seconds - INTRO_SECONDS) / LOOP_SECONDS))
        char, front, back = self._characters(*self._cells(image + GLOW_TINT * glow, kind))
        ink = self.atlas[char.T].transpose(0, 2, 1, 3).reshape(self.grid_size)
        mask = pygame.Surface(self.grid_size, 0, 32)
        pygame.surfarray.blit_array(mask, ink)
        letters = self._layer(front)
        letters.blit(mask, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        pygame.surfarray.blit_array(mask, 0xFFFFFF - ink)
        ground = self._layer(back)
        ground.blit(mask, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        letters.blit(ground, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        light = pygame.surfarray.make_surface((np.clip(glow, 0, 1) * 255 + 0.5).astype(np.uint8).transpose(1, 0, 2))
        self.canvas.fill(BACKGROUND)
        self.canvas.blit(pygame.transform.smoothscale(light, self.grid_size), (0, 0))
        self.canvas.blit(letters, (0, 0), special_flags=pygame.BLEND_RGB_MAX)
        self._draw_hud(bloom_share, opal, int((char != self.blank).sum()))
        return self.canvas

    def _draw_hud(self, bloom: float, opal: float, letters: int) -> None:
        font, margin = self.hud_font, round(HUD_MARGIN * self.k)
        line = round(font.get_linesize() * 1.25)
        lines = ((USERNAME, HUD_COLOR),
                 (f"bloom {bloom:4.0%}   opal {opal:4.0%}", HUD_DIM),
                 (f"letters {letters:,}", HUD_DIM))
        top = self.size[1] - margin - line * len(lines)
        for i, (text, color) in enumerate(lines):
            self.canvas.blit(font.render(text, True, color), (margin, top + i * line))


_worker: dict[str, Painter] = {}


def start_worker(width: int, height: int) -> None:
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame.init()
    pygame.display.set_mode((1, 1), pygame.HIDDEN)
    _worker["painter"] = Painter(width, height)


def draw_frame(index: int, size: tuple[int, int] | None = None) -> bytes:
    frame = _worker["painter"].draw(index / FPS)
    if size:
        frame = pygame.transform.smoothscale(frame, size)
    return pygame.image.tobytes(frame, "RGB")


def open_pool(width: int, height: int):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    return multiprocessing.get_context("spawn").Pool(WORKERS, start_worker, (width, height))


class Exporter:
    MODES = {
        "lossless": ("libx264rgb", "rgb24", ["-qp", "0", "-preset", "veryfast"]),
        "social": ("libx264", "yuv420p",
                   ["-crf", "18", "-preset", "medium", "-movflags", "+faststart"]),
    }

    def __init__(self, mode: str):
        import imageio.v2 as imageio
        codec, pixfmt, params = self.MODES[mode]
        script = Path(__file__).resolve()
        suffix = "" if mode == "social" else f"_{mode}"
        folder = script.parents[1] / VIDEO_FOLDER
        folder.mkdir(exist_ok=True)
        self.path = folder / f"{script.stem}{suffix}.mp4"
        self.temp = self.path.with_suffix(".part.mp4")
        self.writer = imageio.get_writer(str(self.temp), fps=FPS, codec=codec, quality=None,
                                         pixelformat=pixfmt, macro_block_size=2,
                                         ffmpeg_params=params)

    def add(self, frame: np.ndarray) -> None:
        self.writer.append_data(frame)

    def finish(self) -> None:
        self.writer.close()
        self.temp.replace(self.path)

    def cancel(self) -> None:
        self.writer.close()
        self.temp.unlink(missing_ok=True)


class Recorder:
    def __init__(self, pool, width: int, height: int, mode: str):
        self.pool, self.shape = pool, (height, width, 3)
        self.exporter = Exporter(mode)
        self.path = self.exporter.path
        self.total = round((INTRO_SECONDS + LOOP_SECONDS) * FPS)
        self.sent, self.done = 0, 0
        self.jobs = deque()

    def step(self, wait: bool) -> bool:
        while self.sent < self.total and len(self.jobs) < 3 * WORKERS:
            self.jobs.append(self.pool.apply_async(draw_frame, (self.sent,)))
            self.sent += 1
        if self.jobs and (wait or self.jobs[0].ready()):
            self.exporter.add(np.frombuffer(self.jobs.popleft().get(), np.uint8).reshape(self.shape))
            self.done += 1
        if self.done < self.total:
            return False
        self.exporter.finish()
        return True


def start_recorder(*values) -> Recorder:
    try:
        return Recorder(*values)
    except ImportError:
        raise SystemExit('Video kaydı için: py -m pip install "imageio[ffmpeg]"')
    except (OSError, RuntimeError) as err:
        raise SystemExit(f"Kayıt başlatılamadı: {err}")


def run_export(width: int, height: int, mode: str) -> None:
    print("Sahne hazırlanıyor. İlk kare 15-30 saniye sonra gelir, pencere açılmaz; kapatmayın.", flush=True)
    with open_pool(width, height) as pool:
        recorder = start_recorder(pool, width, height, mode)
        try:
            began, finished = 0.0, False
            while not finished:
                finished = recorder.step(wait=True)
                began = began or time.monotonic()
                left = (time.monotonic() - began) / recorder.done * (recorder.total - recorder.done)
                print(f"\rkare {recorder.done}/{recorder.total}, kalan yaklaşık {left:.0f} sn   ", end="", flush=True)
        except BaseException:
            recorder.exporter.cancel()
            raise
    print(f"\nKaydedildi: {recorder.path}")


def run_interactive(width: int, height: int) -> None:
    desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
    fit = min(1.0, desk_w * 0.95 / width, desk_h * 0.88 / height)
    size = (round(width * fit), round(height * fit))
    window = pygame.display.set_mode(size)
    title = Path(__file__).name
    total = round((INTRO_SECONDS + LOOP_SECONDS) * FPS)
    frames: list[pygame.Surface] = []
    clock = pygame.time.Clock()
    index, paused, playing, note = 0, False, False, "Shift+S: kaydet"
    recorder: Recorder | None = None
    print("Kareler hazırlanıyor; hazır olunca video akıcı oynar. Shift+S: kaydet, SPACE: duraklat, R: başa dön, ESC: çık.")
    with open_pool(width, height) as pool:
        jobs = [pool.apply_async(draw_frame, (i, size)) for i in range(total)]
        began = 0.0
        try:
            while True:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        return
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            return
                        if event.key == pygame.K_SPACE:
                            paused = not paused
                        elif event.key == pygame.K_r:
                            index = 0
                        elif event.key == pygame.K_s and recorder is None:
                            recorder = start_recorder(pool, width, height, "social" if event.mod & pygame.KMOD_SHIFT else "lossless")
                while len(frames) < total and jobs[len(frames)].ready():
                    frames.append(pygame.image.frombytes(jobs[len(frames)].get(), size, "RGB"))
                    began = began or time.monotonic()
                ready = len(frames)
                if not playing and ready > 1:
                    left = (time.monotonic() - began) / (ready - 1) * (total - ready)
                    playing = ready == total or (ready > total // 4 and left * 1.3 < ready / FPS)
                if recorder:
                    note = f"kaydediliyor %{100 * recorder.done // total}"
                    if recorder.step(wait=False):
                        note = f"kaydedildi: {recorder.path.name}"
                        print(f"Kaydedildi: {recorder.path}")
                        recorder = None
                state = note if ready == total else f"hazırlanıyor %{100 * ready // total}"
                pygame.display.set_caption(f"{title} - {state}")
                if frames:
                    shown = min(index, ready - 1) if playing else 0
                    window.blit(frames[shown], (0, 0))
                    if playing and not paused:
                        index = (shown + 1) % total
                if not playing:
                    window.fill(HUD_COLOR, (0, 0, size[0] * ready // total, 4))
                pygame.display.flip()
                clock.tick(FPS)
        finally:
            if recorder:
                recorder.exporter.cancel()
                print("Kayıt bitmeden pencere kapatıldı, video kaydedilmedi.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Siyah zeminde ışıkla çizilip açan sedef renkli laleler")
    parser.add_argument("--scale", type=float, default=VIDEO_SCALE, help="tuval ölçeği (2 = 4K)")
    parser.add_argument("--export", choices=tuple(Exporter.MODES), help="tam döngüyü kaydet ve çık")
    args = parser.parse_args()
    if not 0.2 <= args.scale <= 4.0:
        parser.error("--scale 0.2 ile 4 arasında olmalı")
    width, height = (2 * round(v * args.scale / 2) for v in (WIDTH, HEIGHT))

    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
    sys.dont_write_bytecode = True
    if args.export:
        run_export(width, height, args.export)
        return
    pygame.init()
    try:
        run_interactive(width, height)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()

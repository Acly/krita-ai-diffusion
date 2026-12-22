from typing import NamedTuple

from PyQt6.QtCore import QPointF

from .image import Extent
from .util import batched


class Point(NamedTuple):
    x: float = 0
    y: float = 0

    @staticmethod
    def from_qt(qpoint: QPointF):
        return Point(qpoint.x(), qpoint.y())


body_parts = [
    "Nose",  # 0
    "Neck",  # 1
    "RShoulder",  # 2
    "RElbow",  # 3
    "RWrist",  # 4
    "LShoulder",  # 5
    "LElbow",  # 6
    "LWrist",  # 7
    "RHip",  # 8
    "RKnee",  # 9
    "RAnkle",  # 10
    "LHip",  # 11
    "LKnee",  # 12
    "LAnkle",  # 13
    "REye",  # 14
    "LEye",  # 15
    "REar",  # 16
    "LEar",  # 17
]
body_joint_count = len(body_parts)

hand_parts = [
    "Thumb1",  # 1
    "Thumb2",  # 2
    "Thumb3",  # 3
    "Thumb4",  # 4
    "Index1",  # 5
    "Index2",  # 6
    "Index3",  # 7
    "Index4",  # 8
    "Middle1",  # 9
    "Middle2",  # 10
    "Middle3",  # 11
    "Middle4",  # 12
    "Ring1",  # 13
    "Ring2",  # 14
    "Ring3",  # 15
    "Ring4",  # 16
    "Pinky1",  # 17
    "Pinky2",  # 18
    "Pinky3",  # 19
    "Pinky4",  # 20
]
hand_joint_count = len(hand_parts)
right_wrist = body_parts.index("RWrist")
left_wrist = body_parts.index("LWrist")
right_hand_offset = body_joint_count
left_hand_offset = right_hand_offset + hand_joint_count
joint_count = body_joint_count + 2 * hand_joint_count

default_positions = [
    Point(153, 107),  # Nose
    Point(152, 146),  # Neck
    Point(128, 146),  # RShoulder
    Point(116, 193),  # RElbow
    Point(100, 238),  # RWrist
    Point(176, 146),  # LShoulder
    Point(188, 193),  # LElbow
    Point(204, 238),  # LWrist
    Point(131, 227),  # RHip
    Point(129, 311),  # RKnee
    Point(128, 394),  # RAnkle
    Point(174, 227),  # LHip
    Point(176, 311),  # LKnee
    Point(178, 394),  # LAnkle
    Point(143, 100),  # REye
    Point(162, 100),  # LEye
    Point(132, 105),  # REar
    Point(174, 105),  # LEar
]

body_bone_connection = [
    (1, 2),  # 0
    (1, 5),  # 1
    (2, 3),  # 2
    (3, 4),  # 3
    (5, 6),  # 4
    (6, 7),  # 5
    (1, 8),  # 6
    (8, 9),  # 7
    (9, 10),  # 8
    (1, 11),  # 9
    (11, 12),  # 10
    (12, 13),  # 11
    (1, 0),  # 12
    (0, 14),  # 13
    (14, 16),  # 14
    (0, 15),  # 15
    (15, 17),  # 16
]
assert len(body_bone_connection) == body_joint_count - 1

hand_bone_connection = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
]


def _map_hand_joint(joint: int, wrist: int, offset: int):
    return wrist if joint == 0 else offset + joint - 1


body_bone_count = len(body_bone_connection)
bone_connection = (
    body_bone_connection
    + [
        (
            _map_hand_joint(a, right_wrist, right_hand_offset),
            _map_hand_joint(b, right_wrist, right_hand_offset),
        )
        for a, b in hand_bone_connection
    ]
    + [
        (
            _map_hand_joint(a, left_wrist, left_hand_offset),
            _map_hand_joint(b, left_wrist, left_hand_offset),
        )
        for a, b in hand_bone_connection
    ]
)
assert len(bone_connection) == joint_count - 1

body_colors = [
    "ff0000",
    "ff5500",
    "ffaa00",
    "ffff00",
    "aaff00",
    "55ff00",
    "00ff00",
    "00ff55",
    "00ffaa",
    "00ffff",
    "00aaff",
    "0055ff",
    "0000ff",
    "5500ff",
    "aa00ff",
    "ff00ff",
    "ff00aa",
    "ff0055",
]
hand_colors = [
    "640000",
    "960000",
    "c80000",
    "ff0000",
    "646400",
    "969600",
    "c8c800",
    "ffff00",
    "006432",
    "00964b",
    "00c864",
    "00ff7d",
    "006464",
    "009696",
    "00c8c8",
    "00ffff",
    "640064",
    "960096",
    "c800c8",
    "ff00ff",
]
colors = body_colors + hand_colors + hand_colors
assert len(body_colors) == body_joint_count
assert len(colors) == joint_count


class JointIndex(NamedTuple):
    person: int
    joint: int

    @property
    def id(self):
        return f"P{self.person:02d}_J{self.joint:02d}"


class BoneIndex(NamedTuple):
    person: int
    bone: int

    @property
    def id(self):
        return f"P{self.person:02d}_B{self.bone:02d}"


def parse_id(string: str):
    if len(string) != 7 or string[0] != "P" or string[3] != "_":
        return None
    try:
        person, part = int(string[1:3]), int(string[5:7])
        if string[4] == "J":
            return JointIndex(person, part)
        elif string[4] == "B":
            return BoneIndex(person, part)
    except ValueError:
        pass  # can't parse number
    return None


def get_connected_bones(joint_id: int):
    return [i for i, (a, b) in enumerate(bone_connection) if joint_id in (a, b)]


class Shape:
    def __init__(self, name: str, position: Point):
        self._name = name
        self._position = QPointF(*position)
        self.removed = False

    def name(self):
        return self._name

    def setName(self, name):
        self._name = name

    def position(self):
        return self._position - QPointF(4, 4)

    def set_position(self, x, y):
        self._position = QPointF(x, y)

    def remove(self):
        self.removed = True


class Pose:
    people_count: int
    joints: dict[JointIndex, Point]
    face_points: dict[int, list[Point]]

    _extent: Extent
    _stroke_width = 4.0
    _radius = 4.0

    def __init__(
        self,
        extent: Extent,
        people_count=0,
        joint_positions: dict[JointIndex, Point] | None = None,
        face_points: dict[int, list[Point]] | None = None,
    ):
        self.extent = extent
        self.people_count = people_count
        self.joints = joint_positions or {}
        self.face_points = face_points or {}

    @staticmethod
    def create_default(extent: Extent, person=0):
        s = extent.shortest_side / 400
        joints = {
            JointIndex(person, i): Point(p.x * s, p.y * s) for i, p in enumerate(default_positions)
        }
        return Pose(extent, 1, joints)

    @staticmethod
    def from_open_pose_json(pose: dict):
        # Format described at https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/master/doc/02_output.md
        if isinstance(pose, list):
            pose = pose[0]  # Newer version of DWPose return a list of pose dicts
        extent = Extent(pose["canvas_width"], pose["canvas_height"])

        def parse_keypoints(
            person: int,
            keypoints: list[float],
            offset=0,
            count=body_joint_count,
        ):
            assert len(keypoints) // 3 == count, "Invalid keypoint count in OpenPose JSON"
            return {
                JointIndex(person, joint + offset): Point(x, y)
                for joint, (x, y, confidence) in enumerate(batched(keypoints, 3))
                if confidence > 0.1
            }

        def parse_hand_keypoints(person: int, keypoints: list[float], wrist: int, offset: int):
            assert len(keypoints) // 3 == 21, "Invalid keypoint count in OpenPose JSON"
            return {
                JointIndex(person, wrist if joint == 0 else offset + joint - 1): Point(x, y)
                for joint, (x, y, confidence) in enumerate(batched(keypoints, 3))
                if confidence > 0.1
            }

        def parse_face_keypoints(keypoints: list[float]):
            assert len(keypoints) % 3 == 0, "Invalid keypoint count in OpenPose JSON"
            return [Point(x, y) for x, y, confidence in batched(keypoints, 3) if confidence > 0.1]

        def parse_person(person: int, keypoints: dict):
            result = {}
            if right_hand := keypoints.get("hand_right_keypoints_2d"):
                result |= parse_hand_keypoints(person, right_hand, right_wrist, right_hand_offset)
            if left_hand := keypoints.get("hand_left_keypoints_2d"):
                result |= parse_hand_keypoints(person, left_hand, left_wrist, left_hand_offset)
            if body := keypoints.get("pose_keypoints_2d"):
                result |= parse_keypoints(person, body)
            return result

        people = pose.get("people", [])
        joints = {}
        face_points = {}
        for person, keypoints in enumerate(people):
            joints |= parse_person(person, keypoints)
            if face := keypoints.get("face_keypoints_2d"):
                if points := parse_face_keypoints(face):
                    face_points[person] = points
        return Pose(extent, len(people), joints, face_points)

    def scale(self, target: Extent):
        s = Point(target.width / self.extent.width, target.height / self.extent.height)
        self.joints = {i: Point(p.x * s.x, p.y * s.y) for i, p in self.joints.items()}
        self.face_points = {
            person: [Point(p.x * s.x, p.y * s.y) for p in points]
            for person, points in self.face_points.items()
        }
        self.extent = target

    def update(self, shapes: list[Shape], resolution=1.0):
        changed = set()
        duplicates = set()
        bones: dict[BoneIndex, Shape] = {}
        new_people: dict[int, int] = {}

        def update_position(index, position):
            self.joints[index] = position
            changed.add(index)

        for shape in shapes:
            index = parse_id(shape.name())
            if isinstance(index, JointIndex):
                pos = (shape.position() + QPointF(self._radius, self._radius)) * resolution
                pos = Point.from_qt(pos)
                previous_pos = self.joints.get(index)
                if previous_pos is None:
                    self.people_count = max(self.people_count, index.person + 1)
                    update_position(index, pos)
                elif index not in duplicates:
                    if pos != previous_pos:
                        update_position(index, pos)
                else:  # shape with same id exists already, probably it was copied
                    person = new_people.setdefault(
                        index.person, self.people_count + len(new_people)
                    )
                    new_index = JointIndex(person, index.joint)
                    shape.setName(new_index.id)
                    update_position(new_index, pos)
                    changed.add(index)
                duplicates.add(index)
            elif isinstance(index, BoneIndex):
                if duplicate := bones.get(index):
                    duplicate.remove()
                bones[index] = shape

        self.people_count += len(new_people)
        if len(changed) == 0:
            return None

        width, height = self.extent.width, self.extent.height
        bones_to_draw = {
            BoneIndex(index.person, connected_bone)
            for index in changed
            for connected_bone in get_connected_bones(index.joint)
        }
        new_bones = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"'
            f' viewBox="0 0 {width} {height}">'
        )

        for bone_index in bones_to_draw:
            bone_shape = bones.get(bone_index)
            if bone_shape:
                bone_shape.remove()
            bone_joints = bone_connection[bone_index.bone]
            joint_a = self.joints.get(JointIndex(bone_index.person, bone_joints[0]))
            joint_b = self.joints.get(JointIndex(bone_index.person, bone_joints[1]))
            if joint_a and joint_b:
                new_bones += self._draw_bone(bone_index, joint_a, joint_b)

        return new_bones + "</svg>"

    def to_svg(self):
        width, height = self.extent.width, self.extent.height
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"'
            f' viewBox="0 0 {width} {height}">'
        )

        for person in range(self.people_count):
            for i, bone in enumerate(bone_connection):
                beg = self.joints.get(JointIndex(person, bone[0]))
                end = self.joints.get(JointIndex(person, bone[1]))
                if beg and end:
                    svg += self._draw_bone(BoneIndex(person, i), beg, end)

        for index, position in self.joints.items():
            svg += self._draw_joint(index, position)

        for person, points in self.face_points.items():
            svg += f'<g id="P{person:02d}_FACE">'
            for i, position in enumerate(points):
                svg += self._draw_face_point(person, i, position)
            svg += "</g>"

        return svg + "</svg>"

    @property
    def extent(self):
        return self._extent

    @extent.setter
    def extent(self, extent):
        self._extent = extent
        self._stroke_width = 4 + max(0, (self.extent.diagonal / 250) - 4)
        self._radius = self._stroke_width

    def _draw_bone(self, index: BoneIndex, a: Point, b: Point):
        color = (
            colors[index.bone]
            if index.bone < body_bone_count
            else colors[bone_connection[index.bone][1]]
        )
        return (
            f'<line id="{index.id}" x1="{a.x}" y1="{a.y}" x2="{b.x}" y2="{b.y}"'
            f' stroke="#{color}" stroke-width="{self._stroke_width}"'
            ' stroke-opacity="0.6"/>'
        )

    def _draw_joint(self, index: JointIndex, pos: Point):
        return (
            f'<circle id="{index.id}" cx="{pos.x}" cy="{pos.y}" r="{self._radius}"'
            f' fill="#{colors[index.joint]}"/>'
        )

    def _draw_face_point(self, person: int, index: int, pos: Point):
        return (
            f'<circle id="P{person:02d}_F{index:02d}" cx="{pos.x}" cy="{pos.y}"'
            f' r="{self._radius * 0.5}" fill="#ffffff"/>'
        )

import linecache
import sys
import math
import numpy as np
import re
import time
import datetime
import re
import collections
from itertools import combinations
from itertools import product
import itertools
import random
from shutil import copyfile
import glob
import os
import shutil
from collections import defaultdict
######################################################
# wirte by Jianchuan Liu XHU  liujianchuan@xhu.edu.cn
# update: 2026-02-09
######################################################
# 
repeat_list = [1,0,0,1,1,0,0,0,1,1,0,1]
# mol information
monomer_gro_name = ["xxx_GMX.gro", "yyy_GMX.gro"]
monomer_itp_name = ["xxx_GMX.itp", "yyy_GMX.itp"]
delete_atom = [[4, 6], [4, 7]]   # 需要删除的原子的序号，从1开始编号的
link_atom_id = [[1, 5], [1, 5]]  # 实际的首尾原子序号，从1开始编号的, !!! [首，尾]  !!!
total_chain_num = 1  # 需要多少个随机排列的链
#####################################################################################
def ReadGMXGro(GroFile):
    '''
    Read single frame .gro file,
    :param GroFile:
    :return: box, moles. moles: list consisted of Molecule class.
    '''
    with open(GroFile, 'r') as f:
        lines = [line.rstrip() for line in f.readlines()]
    totalmoles = []
    openedfile = open(GroFile,'r')
    natoms = len(openedfile.readlines()) - 3
    boxv = np.array(list(map(float, lines[2 + natoms].split())))

    atoms = lines[2: 3 + natoms]
    n = 0
    while n < natoms:
        name = atoms[n][:10].strip()
        typename = atoms[n][5:10].strip()
        coordinates = []
        symbols = []
        mole = []
        for nextn in range(n, natoms + 1):
            coordinates.append(list(map(float, atoms[nextn][20:44].split())))
            symbols.append((atoms[nextn][10:15]).strip())
            if nextn + 1 == natoms or atoms[nextn + 1][:10].strip() != name:
                break
        line1 = 0
        for info1 in symbols:
            atomlist = []
            x = coordinates[line1][0]
            y = coordinates[line1][1]
            z = coordinates[line1][2]
            atomlist.append(typename)
            atomlist.append(info1)
            atomlist.append(x)
            atomlist.append(y)
            atomlist.append(z)
            mole.append(atomlist)
            line1 += 1
        totalmoles.append(mole)
        n = nextn + 1
    openedfile.close()
    f.close()
    return natoms, boxv, totalmoles

def CreateNewGro(new_gro_file,new_gro_list):
    '''
    Read new gro file name, new gro list and box vector
    :param new_gro_file:
    :param new_gro_list:
    :param resid:
    :param natom:
    :return:
    '''
    all_resname = []
    resid = 1
    natom = 1
    #read total molecle
    if len(new_gro_list) > 0:
        for info1 in new_gro_list:
            all_resname.append(info1[0][0])
            # read single molecle
            for info2 in info1:
                # read single atomic information
                resname = info2[0]
                atomtype = info2[1]
                x = float(info2[2])
                y = float(info2[3])
                z = float(info2[4])
                #print(resid, resname, atomtype, natom, x, y, z)
                natom = (natom - 1) % 99999 + 1
                new_gro_file.write("%5d%-5s%5s%5d%8.3f%8.3f%8.3f\n" %
                              (resid, resname, atomtype, int(natom), x, y, z))
                natom += 1
            resid += 1

def rotated(mol_info,head_id,tail_id,distance):
    #print(mol_info[0])
    atom_coords = [row[2:] for row in mol_info[0]]
    atom_info = [row[:2] for row in mol_info[0]]
    #print(atom_info)
    atom_coords= np.array(atom_coords)
    #print(atom_coords)
    # 计算向量
    #vector = atom_coords[tail_id] - atom_coords[head_id]
    # 已知的基向量
    base_vector = np.array([1, 0, 0])
    
    # 两个点的坐标
    #point1 = np.array([3, 0, 0])
    #point2 = np.array([0, 4, 6])
    
    # 计算两个点构成的向量
    vector_to_rotate = atom_coords[tail_id] - atom_coords[head_id]
    
    # 计算向量与基向量的夹角
    angle = np.arccos(np.dot(vector_to_rotate, base_vector) / (np.linalg.norm(vector_to_rotate) * np.linalg.norm(base_vector)))
    
    # 计算旋转轴，这是两个向量的叉积
    rotation_axis = np.cross(vector_to_rotate, base_vector)
    
    # 标准化旋转轴
    rotation_axis = rotation_axis / np.linalg.norm(rotation_axis)
    
    # 创建旋转矩阵，使用Rodrigues' rotation formula
    rotation_matrix = np.array([
        [np.cos(angle) + rotation_axis[0]**2 * (1 - np.cos(angle)),
         rotation_axis[0] * rotation_axis[1] * (1 - np.cos(angle)) - rotation_axis[2] * np.sin(angle),
         rotation_axis[0] * rotation_axis[2] * (1 - np.cos(angle)) + rotation_axis[1] * np.sin(angle)],
        [rotation_axis[1] * rotation_axis[0] * (1 - np.cos(angle)) + rotation_axis[2] * np.sin(angle),
         np.cos(angle) + rotation_axis[1]**2 * (1 - np.cos(angle)),
         rotation_axis[1] * rotation_axis[2] * (1 - np.cos(angle)) - rotation_axis[0] * np.sin(angle)],
        [rotation_axis[2] * rotation_axis[0] * (1 - np.cos(angle)) - rotation_axis[1] * np.sin(angle),
         rotation_axis[2] * rotation_axis[1] * (1 - np.cos(angle)) + rotation_axis[0] * np.sin(angle),
         np.cos(angle) + rotation_axis[2]**2 * (1 - np.cos(angle))]
    ])
    
    # 应用旋转矩阵到两个点
    #rotated_point1 = rotation_matrix.dot(point1)
    #rotated_point2 = rotation_matrix.dot(point2)
    #print(atom_coords[0])
    #atom_coords[0] = rotation_matrix.dot(atom_coords[0])
    for index, row in enumerate(atom_coords):
        #print(f"行号: {index}, 行数据: {row}")
        atom_coords[index] = rotation_matrix.dot(atom_coords[index])

    # 计算平移向量，使得旋转后的点1与基向量起点对齐
    translation_vector = base_vector - rotation_matrix.dot(atom_coords[head_id])
    
    # 应用平移到旋转后的两个点
    for index, row in enumerate(atom_coords):
        atom_coords[index] += translation_vector
    #rotated_and_translated_point1 = rotated_point1 + translation_vector
    #rotated_and_translated_point2 = rotated_point2 + translation_vector
    
    # 输出旋转平移后的点坐标
    #print("旋转平移后的点1坐标:", rotated_and_translated_point1)
    #print("旋转平移后的点2坐标:", rotated_and_translated_point2)

    # 平移到原点
    atom_coords -= atom_coords[head_id]
    #print(atom_coords[tail_id],atom_coords[head_id])
    # 平移坐标，向x正方向移动，使得分子不重叠
    #print(atom_coords)
    atom_coords[:, 0] += distance
    atom_coords = np.round(atom_coords, 3)
    #print(atom_coords)
    # 合并原子信息和坐标
    combined_info = np.hstack((atom_info, atom_coords))
    combined_info = combined_info.tolist()
    #print(combined_info)
    return combined_info

def CombineGro(monomer_name, link_atom_id, repeat_num, new_gro_name):
    mol_list = []
    bond_length = 0.143 # nm
    for mol_info in monomer_name:
        natoms, boxv, totalmoles = ReadGMXGro(mol_info)
        mol_list.append([natoms, totalmoles])

    #print(mol_list[1])
    all_mol = []
    total_natoms = 0
    distance = 0
    for repeat in repeat_num:
        #print(repeat)
        mol_info = mol_list[repeat][1]
        #print(mol_info)
        head_xyz = mol_info[0][link_atom_id[repeat][0]-1][2:]
        #print(head_xyz)
        tail_xyz = mol_info[0][link_atom_id[repeat][1]-1][2:]
        #print(tail_xyz)
        head_id = link_atom_id[repeat][0]-1
        tail_id = link_atom_id[repeat][1]-1
        # 旋转分子，使其和x轴重叠，并head原子在原点
        rotated_mol = rotated(mol_info,head_id,tail_id,distance)
        #print(rotated_mol)
        all_mol.append(rotated_mol)
        # 计算平移距离
        distance += math.sqrt((tail_xyz[0] - head_xyz[0]) ** 2 + (tail_xyz[1] - head_xyz[1]) ** 2 + (tail_xyz[2] - head_xyz[2]) ** 2)
        distance += bond_length
        #print(distance)
        # 总原子个数
        total_natoms += mol_list[repeat][0]
    #print(len(all_mol))
    #print(total_natoms)
    gro_file = open(new_gro_name+".gro", 'w+')
    now_time = time.strftime("%a %b %d %H:%M:%S %Y", time.localtime())
    gro_file.write("%s\n" % ('Generated on ' + str(now_time)))
    gro_file.write("%5d\n" % total_natoms)
    # 输出gro格式
    CreateNewGro(gro_file,all_mol)
    gro_file.write("%10.5f%10.5f%10.5f\n" % (80,80,80))
    gro_file.close()

##########################################################################################################
#
def WroInfo2(Filename):
    '''
    print wrong information
    '''
    print("!"*55)
    print('This file cannot be found or format error: {:s}'.format(Filename))
    print("!"*55)
    sys.exit()
    return
#
def GetLineNum(FileName, KeyWord):
    '''
    fine line number
    :param FileName:
    :param KeyWord:
    :return: LineList list and LineTotal
    '''
    filename = open(FileName,'r')
    LineTotal = len(filename.readlines())
    n = 0
    LineList = []
    while n <= LineTotal:
        LineData = str(linecache.getline(FileName, n))
        #info = LineData.find(KeyWord)
        #KeyWord1 =  re.compile(r'\s?\[\s.*%s\s.*\]\s.*' % KeyWord)
        #print(KeyWord)
        info = re.search(KeyWord, LineData)
        #info = KeyWord1.search(LineData)
        if info == None:
            pass
        else:
            LineList.append(n)
        n += 1
    filename.close()
    return LineList, LineTotal
#
def GetFile(FileName):
    '''
    Read file as a list
    :param FileName:
    :return: FileDetaill list
    '''
    FileDetail = []
    with open(FileName) as file:
        for info in file:
            FileDetail.append(info)
    file.close()
    return FileDetail
#
def GetItpFrag(FileName, FragNameBegin, FragNameEnd="",Order=0):
    '''
    get itp file fragement infromation, [ bonds] or [ angle ] etc.
    :param FileName: itp file name
    :param FragNameBegin,FragNameEnd: bonds  angle  pair  etc.
    :return: FragmentList list
    '''
    FragmentList = []
    TwoDimensionList = []
    keyword1 = r'\s?\[\s.*%s\s.*\]\s.*' % FragNameBegin
    keyword2 = r'\s?\[\s.*%s\s.*\]\s.*' % FragNameEnd
    LineBegin, TotalLine = GetLineNum(FileName, keyword1)
    LineBegin = LineBegin[Order] + 1
    while LineBegin <= TotalLine:
        LineData = str(linecache.getline(FileName, LineBegin))
        if re.match(keyword2, LineData) != None:
            break
        elif re.match(r'\s?;\s?.*', LineData) == None and len(LineData.strip()) > 1:
            FragmentList.append(LineData)
            TwoDimensionList.append(LineData.split())
        LineBegin += 1
    return FragmentList,TwoDimensionList
#
def AllItpfragDict(FileName,TopParentList):
    '''
    split file to fragment of  ParentList
    :param FileName:
    :param TopParentList:
    :return: Dict of fragment about all parentlist
    '''
    FragDict = {}
    for info in TopParentList:
        LineNum = GetLineNum(FileName, info)[0]
        LineLen = len(LineNum)
        if LineLen == 1:
            FragmentList,TwoDimensionList = GetItpFrag(FileName, info, "",LineLen-1)
            FragDict.update({info: TwoDimensionList})
        else:
            m = 1
            TmpList = []
            while m <= LineLen:
                FragmentList,TwoDimensionList = GetItpFrag(FileName, info, "",m-1)
                TmpList += TwoDimensionList
                m += 1
            FragDict.update({info: TmpList})
    return FragDict
#
def WriteNewItp(new_itp_file, Keywrod, fragment,AddNum=0):
    if Keywrod == "atoms":
        for info in fragment:
            new_itp_file.write("%6d%5s%6d%6s%6s%5d%13.5f%13.5f\n" %
                            (int(info[0]) + AddNum, info[1], int(info[2]), info[3], info[4],
                             int(info[5]) + AddNum, float(info[6]), float(info[7])))
    elif Keywrod == "bonds":
        for info in fragment:
            new_itp_file.write("%6d%7d%4d" % (int(info[0])+AddNum,int(info[1])+AddNum,int(info[2])))
            n = 1
            for info1 in info:
                if n >= 4:
                    new_itp_file.write("   %s" % info1)
                n += 1
            new_itp_file.write("\n")
    elif Keywrod == "pairs":
        for info in fragment:
            new_itp_file.write("%6d%7d%4d" % (int(info[0])+AddNum,int(info[1])+AddNum,int(info[2])))
            n = 1
            for info1 in info:
                if n >= 4:
                    new_itp_file.write("   %s" % info1)
                n += 1
            new_itp_file.write("\n")
    elif Keywrod == "angles":
        for info in fragment:
            new_itp_file.write("%6d%7d%7d%7d" % (int(info[0])+AddNum,int(info[1])+AddNum,int(info[2])+AddNum,int(info[3])))
            n = 1
            for info1 in info:
                if n >= 5:
                    new_itp_file.write("   %s" % info1)
                n += 1
            new_itp_file.write("\n")
    elif Keywrod == "dihedrals":
        for info in fragment:
            new_itp_file.write("%6d%7d%7d%7d%7d" % (int(info[0])+AddNum,int(info[1])+AddNum,int(info[2])+AddNum,
                                                     int(info[3])+AddNum,int(info[4])))
            n = 1
            for info1 in info:
                if n >= 6:
                    new_itp_file.write("   %s" % info1)
                n += 1
            new_itp_file.write("\n")
    else:
        print("!!! Unrecognized keyword: %s !!!" % Keywrod)
        sys.exit()


##########################################################################################################
def CombineITP(mol_atom_num, repeat_num, new_itp_name, monomer_itp_name, all_bond_info):
    TopParentList = ["atoms", "bonds", "pairs", "angles", "dihedrals"]
        # 
    args = []
    for info in repeat_num:
        args.append(monomer_itp_name[info])
        args.append('1')
    if (len(args) % 2) == 0:
        pass
    else:
        print("Incorrect input,Please Check!!!")
        sys.exit()
    itp_name = []
    itp_name_num = {}
    n1 = 1
    for info in args:
        if (n1 % 2) != 0:
            itp_name.append(args[n1-1])
            itp_name_num[args[n1-1]] = args[n1]
        else:
            pass
        n1 += 1
    #print(itp_name)
    new_itp_file = open(new_itp_name+".itp", 'w+')
    new_itp_file.write("; Merge itp files (%s)\n" % ', '.join(itp_name))
    new_itp_file.write("[ moleculetype ]\n; Name   nrexcl\n%s     3\n" % new_itp_name)
    all_itp_info = []
    all_atom_mol_num = []
    for info in itp_name:
        atom_num = len(GetItpFrag(info, "atoms", FragNameEnd="", Order=0)[0])
        mol_num = int(itp_name_num[info])
        frag_dict = AllItpfragDict(info,TopParentList)
        all_itp_info.append(frag_dict)
        all_atom_mol_num.append(atom_num)
        all_atom_mol_num.append(mol_num)
    for info1 in TopParentList:
        new_itp_file.write("[ %s ]\n" % info1)
        n2 = 1
        #n4 = -int(all_atom_mol_num[0])
        n4 = 0
        for info2 in all_itp_info:
            n3 = 1
            mol_num1 = int(all_atom_mol_num[n2])
            atom_num1 = int(all_atom_mol_num[n2 - 1])
            while n3 <= mol_num1:
                #n4 += atom_num1
                #print(mol_num1,atom_num1)
                #print(n4)
                fragment = info2[info1]
                WriteNewItp(new_itp_file, info1, fragment, n4)
                n4 += atom_num1
                n3 += 1
            n2 += 2
    # 添加链接关系
    total_mol_bonded_info = all_bond_info
    #print(total_mol_bonded_info["10"]["bonds"])
    mol_num = len(repeat_num)
    atom1_num = 0
    atom2_num = 0
    for mol_id in range(mol_num-1):
        id_b = repeat_num[mol_id]
        id_e = repeat_num[mol_id+1]
        id_str = str(id_b)+str(id_e)
        #print(id_str)
        mol_bonded_info = total_mol_bonded_info[id_str]
        atom2_num += mol_atom_num[id_b]
        #print(mol_bonded_info)
        for info in mol_bonded_info["bonds"]:
            #print(info)
            atom1 = int(info[0])
            atom2 = int(info[1])
            funct = int(info[2])
            r0 = info[3]
            k = info[4]
            #print(atom1,atom2)
            #other = ""
            #for oth in info[2:]:
            #    other += "%15.10f" % oth
            ##print(other)
            atom1 += atom1_num
            atom2 += atom2_num 
            #print(atom1, atom2)
            #atom1_num = atom2_num
            bonds_info = "%6d" % atom1 + "%7d" % atom2 + "%4d" % funct + "%15.6f" % r0 + "%15.6f" % k + " ; user define"
            new_itp_file.write(" [ bonds ]\n")
            new_itp_file.write("%s\n" % bonds_info)
            
        for info in mol_bonded_info["angles1"]:
            atom1 = int(info[0])
            atom2 = int(info[1])
            atom3 = int(info[2])
            funct = int(info[3])
            theta0 = float(info[4])
            k = float(info[5])
            #print(other)
            atom1 += atom1_num
            atom2 += atom1_num
            atom3 += atom2_num
            angles_info = "%6d" % atom1 + "%7d" % atom2 + "%7d" % atom3 + "%4d" % funct + "%15.6f" % theta0 + "%15.6f" % k + " ; user define"
            #print(angles_info)
            new_itp_file.write(" [ angles ]\n")
            new_itp_file.write("%s\n" % angles_info)
        for info in mol_bonded_info["angles2"]:
            atom1 = int(info[0])
            atom2 = int(info[1])
            atom3 = int(info[2])
            funct = int(info[3])
            theta0 = float(info[4])
            k = float(info[5])
            #print(other)
            atom1 += atom1_num
            atom2 += atom2_num
            atom3 += atom2_num
            angles_info = "%6d" % atom1 + "%7d" % atom2 + "%7d" % atom3 + "%4d" % funct + "%15.6f" % theta0 + "%15.6f" % k + " ; user define"
            new_itp_file.write(" [ angles ]\n")
            new_itp_file.write("%s\n" % angles_info)  
        for info in mol_bonded_info["dihedrals"]:
            atom1 = int(info[0])
            atom2 = int(info[1])
            atom3 = int(info[2])
            atom4 = int(info[3])
            other = ""
            for oth in info[4:]:
                other += "%15s" % oth
            #print(other)
            atom1 += atom1_num
            atom2 += atom1_num
            atom3 += atom2_num
            atom4 += atom2_num
            dihedral_info = "%10d" % atom1 + "%10s" % atom2 + "%10s" % atom3 + "%10s" % atom4 + other + " ; user define"
            #print(dihedral_info)
            new_itp_file.write(" [ dihedrals ]\n")
            new_itp_file.write("%s\n" % dihedral_info) 
            
        atom1_num = atom2_num
        
            
    new_itp_file.close()
    return
##################################################################
def parse_itp_file(file_path):
    """
    解析GROMACS ITP文件, 按照[]字段分别存储内容
    """
    sections = defaultdict(list)
    current_section = None
    
    with open(file_path, 'r') as file:
        for line in file:
            line = line.strip()
            
            # 跳过空行和注释行
            if not line or line.startswith(';'):
                continue
                
            # 检测新的节(section)
            section_match = re.match(r'\[(.+)\]', line)
            if section_match:
                current_section = section_match.group(1).strip()
                #print(current_section)
                continue
                
            # 将行添加到当前节
            if current_section:
                sections[current_section].append(line)
    #print(sections)
    # 处理不同节的数据
    processed_sections = {}
    
    for section_name, lines in sections.items():
        if section_name == 'moleculetype':
            processed_sections[section_name] = parse_moleculetype(lines)
        elif section_name == 'atoms':
            processed_sections[section_name] = parse_atoms(lines)
        elif section_name == 'bonds':
            processed_sections[section_name] = parse_bonds(lines)
        elif section_name == 'pairs':
            processed_sections[section_name] = parse_pairs(lines)
        elif section_name == 'angles':
            processed_sections[section_name] = parse_angles(lines)
        elif section_name == 'dihedrals':
            processed_sections[section_name] = parse_dihedrals(lines)
        else:
            processed_sections[section_name] = lines
    
    return processed_sections
##################################################################
def parse_moleculetype(lines):
    """解析[moleculetype]节"""
    result = {}
    if lines:
        # 第一行可能是标题行，包含';name nrexcl'
        if lines[0].startswith(';'):
            headers = [h.strip() for h in lines[0][1:].split()]
            if len(lines) > 1:
                data = lines[1].split()
                for i, header in enumerate(headers):
                    if i < len(data):
                        result[header] = data[i]
        else:
            # 没有标题行，直接解析数据
            data = lines[0].split()
            if len(data) >= 2:
                result['name'] = data[0]
                result['nrexcl'] = data[1]
    return result
##################################################################
def parse_atoms(lines):
    """解析[atoms]节, 按原子ID存储"""
    atoms = {}
    
    # 查找标题行
    headers = []
    for i, line in enumerate(lines):
        if line.startswith(';'):
            # 提取标题
            headers = [h.strip() for h in line[1:].split(';')[0].split()]
            break
    
    # 如果没有找到标题行，使用默认标题
    if not headers:
        headers = ['nr', 'type', 'resi', 'res', 'atom', 'cgnr', 'charge', 'mass']
    
    # 解析原子数据
    for line in lines:
        if line.startswith(';'):
            continue
            
        data = line.split()
        if len(data) < len(headers):
            continue
            
        atom_id = data[0]
        atom_info = {}
        
        for i, header in enumerate(headers):
            if i < len(data):
                # 尝试将数值转换为适当类型
                try:
                    if '.' in data[i]:
                        atom_info[header] = float(data[i])
                    else:
                        atom_info[header] = int(data[i])
                except ValueError:
                    atom_info[header] = data[i]
        
        # 添加注释信息（如果有）
        if ';' in line:
            comment = line.split(';', 1)[1].strip()
            atom_info['comment'] = comment
        
        atoms[atom_id] = atom_info
    
    return atoms
##################################################################
def parse_bonds(lines):
    """解析[bonds]节"""
    bonds = []
    for line in lines:
        if line.startswith(';'):
            continue
            
        data = line.split()
        if len(data) >= 3:
            bond = {
                'ai': data[0],
                'aj': data[1],
                'funct': data[2],
                'parameters': data[3:5],
                #'comment': ' '.join(data[5:]) if len(data) > 5 else ''
            }
            bonds.append(bond)
    
    return bonds

def parse_pairs(lines):
    """解析[pairs]节"""
    pairs = []
    for line in lines:
        if line.startswith(';'):
            continue
            
        data = line.split()
        if len(data) >= 3:
            pair = {
                'ai': data[0],
                'aj': data[1],
                'funct': data[2],
                #'comment': ' '.join(data[3:]) if len(data) > 3 else ''
            }
            pairs.append(pair)
    
    return pairs
##################################################################
def parse_angles(lines):
    """解析[angles]节"""
    angles = []
    for line in lines:
        if line.startswith(';'):
            continue
            
        data = line.split()
        if len(data) >= 3:
            angle = {
                'ai': data[0],
                'aj': data[1],
                'ak': data[2],
                'funct': data[3],
                'parameters': data[4:6],
                'comment': ' '.join(data[6:]) if len(data) > 6 else ''
            }
            angles.append(angle)
    return angles
##################################################################
def parse_dihedrals(lines):
    """解析[dihedrals]节"""
    dihedrals = []
    for line in lines:
        if line.startswith(';'):
            continue
            
        data = line.split()
        if len(data) >= 5:
            dihedral = {
                'ai': data[0],
                'aj': data[1],
                'ak': data[2],
                'al': data[3],
                'funct': data[4],
                'parameters': data[5:]
                #'phase': data[5],
                #'kd': data[6],
                #'pn': data[7],
                #'comment': ' '.join(data[8:]) if len(data) > 8 else ''
            }
            dihedrals.append(dihedral)
    
    return dihedrals

##################################################################
def delete_atoms_and_renumber(itp_data, atoms_to_delete, atom_num):
    """
    删除指定原子并重新编号所有相关部分
    
    参数:
    itp_data: 解析后的ITP数据
    atoms_to_delete: 要删除的原子ID列表
    """
    # 转换原子ID为字符串以便比较
    atoms_to_delete = [str(atom_id) for atom_id in atoms_to_delete]
    
    # 把电荷平均加到每个原子上面
    charge_delete = 0
    for delete_atom_id in atoms_to_delete:
        charge_delete += itp_data['atoms'][delete_atom_id]['charge']
    #print(charge_delete)
    avg_charge = charge_delete / atom_num

    # 1. 处理atoms节
    if 'atoms' in itp_data:
        # 删除指定原子
        for atom_id in atoms_to_delete:
            if atom_id in itp_data['atoms']:
                del itp_data['atoms'][atom_id]
        
        # 重新编号原子
        atoms = itp_data['atoms']
        sorted_atoms = sorted(atoms.items(), key=lambda x: int(x[0]))
        new_atoms = {}
        id_mapping = {}  # 存储旧ID到新ID的映射
        
        for new_id, (old_id, atom_info) in enumerate(sorted_atoms, 1):
            new_id_str = str(new_id)
            id_mapping[old_id] = new_id_str
            atom_info['nr'] = new_id
            new_atoms[new_id_str] = atom_info
            atom_info['charge'] += avg_charge

        itp_data['atoms'] = new_atoms

    # 2. 处理bonds节
    if 'bonds' in itp_data:
        new_bonds = []
        for bond in itp_data['bonds']:
            # 如果键中包含要删除的原子，则跳过
            if bond['ai'] in atoms_to_delete or bond['aj'] in atoms_to_delete:
                continue
            
            # 更新原子ID
            new_bond = bond.copy()
            new_bond['ai'] = id_mapping.get(bond['ai'], bond['ai'])
            new_bond['aj'] = id_mapping.get(bond['aj'], bond['aj'])
            new_bonds.append(new_bond)
        
        itp_data['bonds'] = new_bonds
    
    # 3. 处理pairs节
    if 'pairs' in itp_data:
        new_pairs = []
        for pair in itp_data['pairs']:
            # 如果对中包含要删除的原子，则跳过
            if pair['ai'] in atoms_to_delete or pair['aj'] in atoms_to_delete:
                continue
            
            # 更新原子ID
            new_pair = pair.copy()
            new_pair['ai'] = id_mapping.get(pair['ai'], pair['ai'])
            new_pair['aj'] = id_mapping.get(pair['aj'], pair['aj'])
            new_pairs.append(new_pair)
        
        itp_data['pairs'] = new_pairs
    
    # 4. 处理angles节
    if 'angles' in itp_data:
        new_angles = []
        for angle in itp_data['angles']:
            # 如果角中包含要删除的原子，则跳过
            if (angle['ai'] in atoms_to_delete or 
                angle['aj'] in atoms_to_delete or 
                angle['ak'] in atoms_to_delete):
                continue
            
            # 更新原子ID
            new_angle = angle.copy()
            new_angle['ai'] = id_mapping.get(angle['ai'], angle['ai'])
            new_angle['aj'] = id_mapping.get(angle['aj'], angle['aj'])
            new_angle['ak'] = id_mapping.get(angle['ak'], angle['ak'])
            new_angles.append(new_angle)
        
        itp_data['angles'] = new_angles
    
    # 5. 处理dihedrals节
    if 'dihedrals' in itp_data:
        new_dihedrals = []
        for dihedral in itp_data['dihedrals']:
            # 如果二面角中包含要删除的原子，则跳过
            if (dihedral['ai'] in atoms_to_delete or 
                dihedral['aj'] in atoms_to_delete or 
                dihedral['ak'] in atoms_to_delete or 
                dihedral['al'] in atoms_to_delete):
                continue
            
            # 更新原子ID
            new_dihedral = dihedral.copy()
            new_dihedral['ai'] = id_mapping.get(dihedral['ai'], dihedral['ai'])
            new_dihedral['aj'] = id_mapping.get(dihedral['aj'], dihedral['aj'])
            new_dihedral['ak'] = id_mapping.get(dihedral['ak'], dihedral['ak'])
            new_dihedral['al'] = id_mapping.get(dihedral['al'], dihedral['al'])
            new_dihedrals.append(new_dihedral)
        
        itp_data['dihedrals'] = new_dihedrals
    
    return itp_data, id_mapping
##################################################################
def write_itp_file(itp_data, output_file):
    """
    将ITP数据写入文件
    """
    with open(output_file, 'w+') as f:
        # 写入moleculetype节
        if 'moleculetype' in itp_data:
            f.write('[ moleculetype ]\n')
            moltype = itp_data['moleculetype']
            f.write(';name            nrexcl\n')
            #print(moltype['name'])
            f.write("%s     %s\n" % (moltype['name'], moltype['nrexcl']))
            f.write('\n')

        # 写入atoms节
        if 'atoms' in itp_data:
            f.write('[ atoms ]\n')
            f.write(';   nr  type  resi  res  atom  cgnr     charge      mass       ; qtot   bond_type\n')
            
            atoms = itp_data['atoms']
            for atom_id in sorted(atoms.keys(), key=int):
                atom = atoms[atom_id]
                line = f"{atom['nr']:>5} {atom['type']:>5} {atom['resi']:>5} {atom['res']:>4} {atom['atom']:>5} {atom['cgnr']:>5} {atom['charge']:>10.6f} {atom['mass']:>10.5f}"
                if 'comment' in atom:
                    line += f" ; {atom['comment']}"
                f.write(line + '\n')
            f.write('\n')
        
        # 写入bonds节
        if 'bonds' in itp_data and itp_data['bonds']:
            f.write('[ bonds ]\n')
            f.write(';   ai     aj funct   r             k\n')
            for bond in itp_data['bonds']:
                if len(bond['parameters']) == 0:
                    line = f"{bond['ai']:>6} {bond['aj']:>6} {bond['funct']:>5}"
                else:
                    line = f"{bond['ai']:>6} {bond['aj']:>6} {bond['funct']:>5} {bond['parameters'][0]:>12} {bond['parameters'][1]:>12}"
                if bond.get('comment'):
                    line += f" ; {bond['comment']}"
                f.write(line + '\n')
            f.write('\n')
        
        # 写入pairs节
        if 'pairs' in itp_data and itp_data['pairs']:
            f.write('[ pairs ]\n')
            f.write(';   ai     aj    funct\n')
            for pair in itp_data['pairs']:
                line = f"{pair['ai']:>6} {pair['aj']:>6} {pair['funct']:>7}"
                if pair.get('comment'):
                    line += f" {pair['comment']}"
                f.write(line + '\n')
            f.write('\n')
        
        # 写入angles节
        if 'angles' in itp_data and itp_data['angles']:
            f.write('[ angles ]\n')
            f.write(';   ai     aj     ak    funct   theta         cth\n')
            for angle in itp_data['angles']:
                if len(angle['parameters']) == 0:
                    line = f"{angle['ai']:>6} {angle['aj']:>6} {angle['ak']:>6} {angle['funct']:>7}"
                else:
                    line = f"{angle['ai']:>6} {angle['aj']:>6} {angle['ak']:>6} {angle['funct']:>7} {angle['parameters'][0]:>12} {angle['parameters'][1]:>12}"
                if angle.get('comment'):
                    line += f" {angle['comment']}"
                f.write(line + '\n')
            f.write('\n')
        
        # 写入dihedrals节
        if 'dihedrals' in itp_data and itp_data['dihedrals']:
            f.write('[ dihedrals ]\n')
            f.write(';   ai     aj     ak     al   func   phase     kd      pn\n')
            for dihedral in itp_data['dihedrals']:
                if len(dihedral['parameters']) == 0:
                    line = f"{dihedral['ai']:>6} {dihedral['aj']:>6} {dihedral['ak']:>6} {dihedral['al']:>6} {dihedral['funct']:>5}"
                else:
                    line = f"{dihedral['ai']:>6} {dihedral['aj']:>6} {dihedral['ak']:>6} {dihedral['al']:>6} {dihedral['funct']:>5} {' '.join(str(p) for p in dihedral['parameters']):>7}"
                if dihedral.get('comment'):
                    line += f" {dihedral['comment']}"
                f.write(line + '\n')
            f.write('\n')
        '''
        # 写入其他节
        for section_name in itp_data:
            if section_name not in ['moleculetype', 'atoms', 'bonds', 'pairs', 'angles', 'dihedrals']:
                f.write(f'[ {section_name} ]\n')
                for line in itp_data[section_name]:
                    f.write(line + '\n')
                f.write('\n')
        '''
def get_new_indices(orig, removed):
    return [None if i in removed else i - sum(1 for r in removed if r < i) for i in orig]

def parse_itp_bonds(itp_file, target_atom_id):
    """
    解析ITP文件，找到与指定原子有键连接的所有原子
    
    参数:
        itp_file: ITP文件路径
        target_atom_id: 目标原子ID
    
    返回:
        二维列表: [[id1, type1], [id2, type2], ...]
    """
    atoms = {}  # 原子ID -> 类型
    bonds = []  # 键对列表
    
    section = None
    
    with open(itp_file, 'r') as f:
        for line in f:
            line = line.strip()
            
            # 检测section开始
            if line.startswith('['):
                match = re.match(r'\[(\s*)?(\w+)(\s*)?\]', line)
                if match:
                    section = match.group(2).lower()
                continue
            
            # 跳过空行和注释
            if not line or line.startswith(';'):
                continue
            
            # 解析atoms部分
            if section == 'atoms':
                # 使用正则表达式匹配数字开头
                if re.match(r'^\d', line):
                    parts = line.split()
                    try:
                        atom_id = int(parts[0])
                        atom_type = parts[1]
                        atoms[atom_id] = atom_type
                    except (ValueError, IndexError):
                        continue
            
            # 解析bonds部分
            elif section == 'bonds':
                # 使用正则表达式匹配数字开头
                if re.match(r'^\d', line):
                    parts = line.split()
                    try:
                        atom1 = int(parts[0])
                        atom2 = int(parts[1])
                        bonds.append((atom1, atom2))
                    except (ValueError, IndexError):
                        continue
    
    # 查找键连接的原子
    result = []
    for a1, a2 in bonds:
        if a1 == target_atom_id and a2 in atoms:
            result.append([a2, atoms[a2]])
        elif a2 == target_atom_id and a1 in atoms:
            result.append([a1, atoms[a1]])
    
    return result, [target_atom_id, atoms[target_atom_id]]

def ReadBonded(file_name):
    file_list = []
    with open(file_name, 'r') as file:
        for line in file:
            line = line.strip()  
            if line == '' or ';' in line:
                continue
            else:
                words = line.split()
                file_list.append(words)
    bonded_dict = {}
    bonded_list = []
    num = 0
    for info in file_list:
        num += 1
        if info[0] == "[":
            if len(bonded_list) > 0:
                bonded_dict[bonded_info] = bonded_list
            bonded_info = info[1]
            bonded_list = []
        if info[0] != "[":
            bonded_list.append(info)
        if num == len(file_list):
            bonded_dict[bonded_info] = bonded_list
    return bonded_dict

####################################################
print("Program begin Runing....")
# 删除gro原子
mol_atom_num = []  # 每个分子对应的原子个数（删除链接原子上面的H后）
mol_id = 0
monomer_gro_name_modified = []
for gro in monomer_gro_name:
    natoms, boxv, totalmoles = ReadGMXGro(gro)
    delete_atom_id = delete_atom[mol_id]
    for i in sorted([x - 1 for x in delete_atom_id], reverse=True):
        del totalmoles[0][i]
    gro_file = open("mol%s.gro" % str(mol_id), 'w+')
    now_time = time.strftime("%a %b %d %H:%M:%S %Y", time.localtime())
    gro_file.write("%s\n" % ('Generated on ' + str(now_time)))
    gro_file.write("%5d\n" % int(natoms - 2))
    mol_atom_num.append(int(natoms - 2))
    # 输出gro格式
    CreateNewGro(gro_file, totalmoles)
    gro_file.write("%10.5f%10.5f%10.5f\n" % (boxv[0], boxv[1], boxv[2]))
    gro_file.close()
    monomer_gro_name_modified.append("mol%s.gro" % str(mol_id))
    mol_id += 1

# 删除itp原子
mol_id = 0
monomer_itp_name_modified = []
for itp in monomer_itp_name:
    # 要删除的原子ID列表
    atoms_to_delete = delete_atom[mol_id]  
    itp_data = parse_itp_file(itp)
    #print(itp_data)
    moleculetype = itp_data.get('moleculetype')
    #print(moleculetype)
    atoms = itp_data.get('atoms')
    #print(atoms)
    bonds = itp_data.get('bonds')
    #print(bonds)
    pairs = itp_data.get('pairs')
    #print(pairs)
    angles = itp_data.get('angles')
    #print(angles)
    dihedrals = itp_data.get('dihedrals')
    #print(dihedrals)
    atom_num = len(atoms) - len(atoms_to_delete)
    #print(atom_num)
    modified_data, id_mapping = delete_atoms_and_renumber(itp_data, atoms_to_delete, atom_num)
    write_itp_file(modified_data, "mol%s.itp" % str(mol_id))
    monomer_itp_name_modified.append("mol%s.itp" % str(mol_id))
    mol_id += 1

link_atom_id_modified = []
for link in range(len(link_atom_id)):
    link_atom_id_modified.append(get_new_indices(link_atom_id[link], delete_atom[link]))

# 识别和链接原子成键的原子的id和type，以及链接原子自身的type
bond_info = []  # 和链接原子成键的原子的id和type
link_info = []  # 链接原子自身的type
for index, value in enumerate(link_atom_id_modified):
    tmp1 = []
    tmp2 = []
    for link in value:
        link1, link2 = parse_itp_bonds("mol%s.itp" % index, link)
        tmp1.append(link1)
        tmp2.append(link2)
    bond_info.append(tmp1)
    link_info.append(tmp2)
#print(bond_info)
#print(link_info[0])
bond_param = ReadBonded("gaff_bonded.dat")
#print(file['bonds'])
all_bond_info = {}
mol_list = ["%s" % i for i in range(len(mol_atom_num))]
for mol_pair in itertools.product(mol_list, repeat=2):
    # 循环每个分子组合顺序
    pair_bond_info = {}
    pair = mol_pair[0]+mol_pair[1]
    #print(pair)
    mol_id_1 = int(mol_pair[0])
    mol_id_2 = int(mol_pair[1])
    #print(mol_id_1)
    # 添加bond
    atom_head_id = str(link_info[mol_id_1][1][0])
    atom_tail_id = str(link_info[mol_id_2][0][0])
    atom_head_type = link_info[mol_id_1][1][1]
    atom_tail_type = link_info[mol_id_2][0][1]
    # 插入寻找type链接关系的函数，返回r0和k
    bonds_p = bond_param['bonds']
    found_param = False
    for param in bonds_p:
        bond_type1 = atom_head_type + '-' + atom_tail_type
        bond_type2 = atom_tail_type + '-' + atom_head_type
        if param[0] == bond_type1 or param[0] == bond_type2:
            k = float(param[1]) * 4.184 * 100 * 2  # kcal/mol/A^2 to kJ/mol/nm^2
            r0 = float(param[2]) * 0.1 #  A to nm
            found_param = True
    if found_param == False:
        print("!!!! No parameter %s or %s was found. Please check the bonged.dat file." % (bond_type1, bond_type2))
        sys.exit()
    pair_bond_info["bonds"] = [[atom_head_id, atom_tail_id, '1', r0, k]]
    #print(atom_head_type, atom_tail_type)
    # 添加angles1
    angles1 = []
    
    #print(bond_info[mol_id_1][1])
    for left_atom in bond_info[mol_id_1][1]:  # 和尾原子链接的原子id和type
        left_atom_id = str(left_atom[0])
        left_atom_type = left_atom[1]
        #angle is left_atom_id-atom_head_id-atom_tail_id
        # 插入寻找type关系的函数，返回theta0和k
        angles_p = bond_param['angles']
        found_param = False
        for param in angles_p:
            angle_type1 = left_atom_type + '-' + atom_head_type + '-' + atom_tail_type
            angle_type2 = atom_head_type + '-' + atom_tail_type + '-' + left_atom_type
            if param[0] == angle_type1 or param[0] == angle_type2:
                k = float(param[1]) * 4.184 * 2  # kcal/mol/rad^2 to kJ/mol/rad^2
                theta0 = float(param[2])
                found_param = True
        if found_param == False:
            print("!!!! No parameter %s or %s was found. Please check the bonged.dat file." % (angle_type1, angle_type2))
            sys.exit()
        angles1.append([left_atom_id, atom_head_id, atom_tail_id, '1', theta0, k])
    pair_bond_info["angles1"] = angles1
    # 添加angles2
    angles2 = []
    for right_atom in bond_info[mol_id_2][0]:  # 和首原子链接的原子id和type
        right_atom_id = str(right_atom[0])
        right_atom_type = right_atom[1]
        #angle is atom_head_id-atom_tail_id-right_atom_id
        # 插入寻找type关系的函数，返回thta0和k
        angles_p = bond_param['angles']
        found_param = False
        for param in angles_p:
            angle_type1 = right_atom_type + '-' + atom_head_type + '-' + atom_tail_type
            angle_type2 = atom_head_type + '-' + atom_tail_type + '-' + right_atom_type
            if param[0] == angle_type1 or param[0] == angle_type2:
                k = float(param[1]) * 4.184 * 2  # kcal/mol/rad^2 to kJ/mol/rad^2
                theta0 = float(param[2])
                found_param = True
        if found_param == False:
            print("!!!! No parameter %s or %s was found. Please check the bonged.dat file." % (angle_type1, angle_type2))
            sys.exit()
        angles2.append([atom_head_id, atom_tail_id, right_atom_id, '1', theta0, k])
    pair_bond_info["angles2"] = angles2
    # 添加dihedrals
    dihedrals = []
    for left_atom in bond_info[mol_id_1][1]:  # 和尾原子链接的原子id和type
        left_atom_id = str(left_atom[0])
        left_atom_type = left_atom[1]
        for right_atom in bond_info[mol_id_2][0]:  # 和首原子链接的原子id和type
            right_atom_id = str(right_atom[0])
            right_atom_type = right_atom[1]
            # dihedrals is left_atom_id-atom_head_id-atom_tail_id-right_atom_id
            # 插入寻找type关系的函数，返回func   phase     kd      pn
            dihedrals_p = bond_param['dihedrals']
            found_param = False
            for param in dihedrals_p:
                dihedrals_type1 = right_atom_type + '-' + atom_head_type + '-' + atom_tail_type + '-' + left_atom_type
                dihedrals_type2 = left_atom_type + '-' + atom_head_type + '-' + atom_tail_type + '-' + right_atom_type
                if param[0] == dihedrals_type1 or param[0] == dihedrals_type2:
                    func = int(param[1]) 
                    kd = round(float(param[2]) * 4.184, 2) # kcal/mol to kJ/mol
                    phase = float(param[3]) 
                    pn = float(param[4])
                    found_param = True
            if found_param == False:
                for param in dihedrals_p:
                    dihedrals_type3 = 'X' + '-' + atom_head_type + '-' + atom_tail_type + '-' + 'X'
                    dihedrals_type4 = 'X' + '-' + atom_tail_type + '-' + atom_head_type + '-' + 'X'
                    if param[0] == dihedrals_type3 or param[0] == dihedrals_type4:
                        func = int(param[1]) 
                        kd = round(float(param[2]) * 4.184, 2) # kcal/mol to kJ/mol
                        phase = float(param[3]) 
                        pn = float(param[4])
                        print("!!! The parameters of %s were used instead of those of %s." % (dihedrals_type3, dihedrals_type1))
                        found_param = True
            if found_param == False:
                print("!!!! No parameter %s or %s was found. Please check the bonged.dat file." % (dihedrals_type1, dihedrals_type2))
                sys.exit()
            dihedrals.append([left_atom_id, atom_head_id, atom_tail_id, right_atom_id, func, phase, kd, pn])
    pair_bond_info["dihedrals"] = dihedrals
    #print(pair_bond_info)
    all_bond_info[pair] = pair_bond_info
#tmp = readbonded("info.dat")
#print(tmp)
#print(all_bond_info)

#'''
top_file = open("topol.top", 'w+')
include_list = []
molecules = []
repeat_list_copy = repeat_list[:]
for num in range(total_chain_num):
    progress_bar = '#' * (num + 1) + '-' * (total_chain_num - num - 1)
    # 打印进度条和百分比
    print(f'\\r{progress_bar} {num + 1}/{total_chain_num}', end='')
    ###################################################################
    if num != 0:
        random.shuffle(repeat_list_copy)
    print(repeat_list_copy)
    new_gro_name = "Combine"+str(num)
    new_itp_name = "Combine"+str(num)
    include_list.append("#include \"Combine%s.itp\"" % num)
    molecules.append("Combine%s    1" % num)
    CombineGro(monomer_gro_name_modified, link_atom_id_modified, repeat_list_copy, new_gro_name)
    CombineITP(mol_atom_num, repeat_list_copy, new_itp_name, monomer_itp_name_modified, all_bond_info)
######################################################################
top_file.write("[ defaults ]\n")
top_file.write("; nbfunc        comb-rule       gen-pairs       fudgeLJ fudgeQQ\n")
top_file.write("1               2               yes             0.5     0.8333333333\n\n")
top_file.write("[ atomtypes ]\n")
top_file.write(";name   bond_type     mass     charge   ptype   sigma         epsilon       Amb\n\n")
for info in include_list:
    top_file.write("%s\n" % info)
top_file.write("[ system ]\n")
top_file.write("TEST\n")
top_file.write("[ molecules ]\n")
top_file.write("; Compound        nmols\n")
for info in molecules:
    top_file.write("%s\n" % info)
top_file.close()
print("!!! Program done !!!")
######################################################################
#'''

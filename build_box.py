run_gmx_file = open("build_box.sh",'w+')
total_num_num = 100
for num in range(total_num_num):
    if num == 0:
        run_gmx_file.write("gmx insert-molecules -ci Combine%s.gro -o in%s.gro -box 80 -nmol 1\n" % (num,num))
    else:
        run_gmx_file.write("gmx insert-molecules -f in%s.gro -ci Combine%s.gro -o in%s.gro -nmol 1\n" % (num-1,num,num))
run_gmx_file.write("cp in%s.gro box.gro" % num)
run_gmx_file.close()
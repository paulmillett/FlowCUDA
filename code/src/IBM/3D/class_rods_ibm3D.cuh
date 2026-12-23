
# ifndef CLASS_RODS_IBM3D_H
# define CLASS_RODS_IBM3D_H

# include "../../IO/read_ibm_information.cuh"
# include "../../IO/write_vtk_output.cuh"
# include "../../Utils/helper_math.h"
# include "../../D3Q19/scsp/class_scsp_D3Q19.cuh"
# include "kernels_filaments_ibm3D.cuh"
# include "kernels_rods_ibm3D.cuh"
# include "class_capsules_ibm3D.cuh"
# include "data_structs/rod_data.h"
# include "data_structs/tensor.h"
# include "data_structs/neighbor_bins_data.h"
# include "data_structs/radix_sort_data.h"
# include <cuda.h>
# include <curand.h>
# include <curand_kernel.h>
# include <string>


class class_rods_ibm3D {
	
	public:  // treat like a struct
	
	// data:
	int nBeads;
	int nRods;
	int nBeadsPerRod;
	int3 N;
	float dt;
	float repA;
	float repD;
	float lubforceMax;
	float repWall;
	float fricWall;
	float fricWall_smooth;
	float fricWall_anchor;
	float repA_bn;
	float repD_bn;
	float beadFmax;
	float rodFmax;
	float rodTmax;
	float gam;
	float fricT;
	float fricR;
	float L0;
	float chRad;
	float3 Box;
	int3 pbcFlag;
	bool binsFlag;
	bindata bins;
	radixdata radix;	
				
	// host arrays:
	beadrod* beadsH;
	rod* rodsH;
	tensor* StressletH;
		
	// device arrays:
	beadrod* beads;
	rod* rods;
	curandState* states;
	tensor* Stresslet;
	
	// methods:
	class_rods_ibm3D();
	~class_rods_ibm3D();
	void allocate();
	void deallocate();	
	void memcopy_host_to_device();
	void memcopy_device_to_host();
	void create_first_rod();
	void set_pbcFlag(int,int,int);	
	void set_fp(float);
	void set_up(float);
	void set_rods_radii(float);
	void set_rod_radius(int,float);
	void set_rods_types(int);
	void set_rod_type(int,int);
	void set_aspect_ratio(float);
	void set_mobility_coefficients(float,float,float);
	void set_friction_coefficient_translational(float);
	void set_friction_coefficient_rotational(float);
	int get_max_array_size();
	void assign_rodIDs_to_beads();
	void duplicate_rods();	
	void shift_bead_positions(int,float,float,float);
	void rotate_and_shift_bead_positions(int,float,float,float);
	void rotate_and_shift_bead_positions(int,float,float,float,float,float,float);
	void rotate_and_shift_bead_positions_using_orientation_vector(int);
	void randomize_rods(float);
	void randomize_rods_inside_sphere(float,float,float,float,float);
	void randomize_rods_cylinder();
	void randomize_rods_duct();
	void randomize_rods_nozzle(float,float,float,float);
	void randomize_rods_nozzle_backfill(float,float,float,float);
	void randomize_rods_xdir_alligned_cylinder(float,float,float,float);
	void semi_randomize_rods_xdir_alligned_cylinder(float,float,float,float);
	float calc_separation_pbc(float3,float3);
	void stepIBM_Euler(class_scsp_D3Q19&,int,int);
	void stepIBM_Euler_radix(class_scsp_D3Q19&,int,int);
	void stepIBM_Euler_kolmogorov(class_scsp_D3Q19&,int,int);
	void stepIBM_Euler_settling(class_scsp_D3Q19&,float,int,int);
	void stepIBM_Euler_cylindrical_channel(class_scsp_D3Q19&,float,int,int);
	void stepIBM_Euler_nozzle_channel(class_scsp_D3Q19&,float,float,float,float,float,int,int);
	void stepIBM_Euler_nozzle_channel_radix(class_scsp_D3Q19&,float,float,float,float,float,int,int);
	void stepIBM_Euler_push_inside_cylinder(int,float,int,int);
	void stepIBM_Euler_push_inside_duct(int,int,int);
	void stepIBM_Euler_push_inside_slit(int,int,int);
	void stepIBM_Euler_push_inside_nozzle(int,float,float,float,int,int);
	void stepIBM_Euler_relax_rods_in_cylinder(int,float,int,int);
	void stepIBM_Euler_relax_rods_in_duct(int,int,int);
	void stepIBM_Euler_relax_rods_in_slit(int,int,int);
	void stepIBM_Euler_relax_rods_in_nozzle(int,float,float,float,int,int);
	void stepIBM_Euler_relax_rods_3D_periodic(int,int,int);
	void init_rand_kernel(int,int);
	void zero_rod_forces_torques_moments(int,int);
	void set_rod_position_orientation(int,int);
	void update_bead_position_rods(int,int);
	void update_bead_position_rods_singlet(int,int);
	void update_bead_velocity_rods(int,int);
	void update_rod_position_orientation(int,int);
	void update_rod_position_orientation_fluid(int,int);
	void update_rod_position_orientation_no_fluid(int,int);
	void update_rod_position_fluid(int,int);
	void assign_velocity_to_backfill_rods(float,int,int);
	void move_rod_back_to_inlet(float,float,int,int);
	void move_rod_back_to_inlet_random(float,float,float,int,int);
	void zero_bead_forces(int,int);
	void zero_stresslet(int,int);
	void enforce_max_bead_force(int,int);
	void enforce_max_rod_force_torque(int,int);
	void sum_rod_forces_torques_moments(int,int);
	void sum_bead_rod_stresslet(int,int);
	void add_gravity_force_to_beads(float,int,int);
	void unwrap_bead_coordinates(int,int);
	void wrap_bead_coordinates(int,int);	
	void add_xdir_force_to_beads(int,int,float);
	void compute_wall_forces(int,int);
	void build_binMap(int,int);
	void build_cellMap_radix(int,int);
	void reset_bin_lists(int,int);
	void build_bin_lists(int,int);
	void nonbonded_bead_interactions(int,int);
	void nonbonded_bead_interactions_with_friction(int,int);
	void nonbonded_bead_interactions_with_virial(int,int);
	void radix_nonbonded_bead_interactions_with_friction(int,int);
	void radix_reorder_beads(int,int);
	void wall_forces_ydir(int,int);
	void wall_forces_zdir(int,int);
	void wall_forces_ydir_zdir(int,int);
	void compute_wall_forces_cylinder(float,int,int);
	void compute_wall_forces_nozzle(float,float,float,int,int);
	void check_if_rod_contacting_nozzle(float,float,float,int,int);
	void push_beads_inside_sphere(float,float,float,float,int,int);
	void push_rods_inside_cylinder(float,int,int);
	void push_rods_inside_duct(int,int);
	void push_rods_inside_slit(int,int);
	void push_rods_inside_nozzle(float,float,float,int,int);
	void write_output(std::string,int);
	void unwrap_bead_coordinates();
	bool cylinder_overlap(float3,float3,float,float,float);
	void orientation_in_cylindrical_channel(int);
	void output_stresslet_tensor(int);
	void sum_rod_cummulative_outflux(int);
	void count_rod_rod_contacts();
	bool check_rod_overlap(rod,rod);
	bool is_separating_axis(float3,float3,rod,rod);	
};

# endif  // CLASS_RODS_IBM3D_H
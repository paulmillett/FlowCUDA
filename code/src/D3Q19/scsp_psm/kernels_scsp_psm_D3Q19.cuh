# ifndef KERNELS_SCSP_PSM_D3Q19_H
# define KERNELS_SCSP_PSM_D3Q19_H

# include "sphere.h"
# include "radix.h"
# include <cuda.h>



__global__ void psm_zero_forces_D3Q19(
	float*,
	float*,
	float*,
	int);


__global__ void psm_zero_particle_mapping_arrays_D3Q19(
	float*,
	int*,
	int);
		

__global__ void scsp_psm_initial_equilibrium_D3Q19(
	float*,
	float*,
	float*,
	float*,
	float*,										  
	int);


__device__ void equilibrium_populations_psm_D3Q19(
	float*,
	const float,
	const float,
	const float,
	const float,
	const int);
									 

__global__ void scsp_psm_set_boundary_shear_velocity_D3Q19(
	float,
	float,
	float*,
	float*,
	float*,
	float*,
	float*,											  
	int,
	int,
	int,
	int);


__global__ void scsp_psm_add_body_force_D3Q19(
	float,
	float,
	float,
	float*,
	float*,
	float*,
	int);


__global__ void scsp_psm_map_particles_to_lattice_D3Q19(
	float*,
	int*,
	sphere*,
	int,
	int,
	int,
	int,
	int,
	float3,
	int3);													 


__global__ void scsp_psm_map_particles_to_lattice_2_D3Q19(
	float*,
	int*,
	const sphere*,
	int,
	int,
	int,
	int,
	float3,
	int3);


__global__ void scsp_psm_stream_collide_save_D3Q19(
	float*,
    float*,
    float*,
    float*,
    float*,
    float*,
    float*,
    int*,
    int*,
    sphere*,
    float,
    int,
    int,
    int,
    int,
	float3,
	int3);


__global__ void scsp_psm_stream_collide_save_forcing_D3Q19(
	float*,
    float*,
    float*,
    float*,
    float*,
    float*,
	float*,
	float*,
	float*,
    float*,
    int*,
    int*,
    sphere*,
    float,
    int,
    int,
    int,
    int,
	float3,
	int3);
		

__device__ void equilibrium_populations_psm_D3Q19(
	float*,
	const float,
	const float,
	const float,
	const float);
	
	
__device__ void guo_forcing_psm_D3Q19(
	float*,
	const float,
	const float,
	const float,
	const float,
	const float,
	const float,
	const float);


__global__ void scmp_psm_Shan_Chen_Forces_D3Q19(
	float*,
	float*,
	float*,
	float*,
	float*,
	int*,
	int,
	float);


__device__ float psi_SC_SCMP(
	float rho);


__device__ float psi_Carn_Starl_SCMP(
	float rho);


__global__ void scmp_psm_Shan_Chen_Combined_Forces_D3Q19(
	float*,
	float*,
	float*,
	float*,
	float*,
    float*,
    int*,
	int*,
	sphere*,
	int,
	int,
	int,
	int,
	float,
	float,
	float3,
	int3);


__global__ void zero_sphere_forces_torques_D3Q19(
	sphere*,	
	int);


__global__ void zero_sphere_forces_torques_velocities_D3Q19(
	sphere*,	
	int);


__global__ void update_sphere_position_orientation_verlet_1_D3Q19(
	sphere*,
	float,
	float3,
	int3,
	int);


__global__ void update_sphere_position_orientation_verlet_2_D3Q19(
	sphere*,
	float,
	int);


__global__ void sphere_wall_forces_zdir_PSM(
	sphere*,
	contact,
	float,
	int,
	float3);
		

__global__ void sphere_interactions_with_friction_radix_PSM(
	sphere*,
	radixdata_psm,
	const contact,
	int,
	float3,	
	int3);
		

__device__ inline void pairwise_sphere_interaction_forces_with_friction(
	const int, 
	const int,
	const contact,
	sphere*,
	radixdata_psm,
	float3,
	int3);		


__global__ void sphere_interactions_relaxation_radix_PSM(
	sphere*,
	radixdata_psm,
	contact,
	int,
	float3,	
	int3);
		

__device__ inline void pairwise_sphere_interaction_forces_just_repulsion(
	const int, 
	const int,
	const contact,
	sphere*,
	radixdata_psm,
	float3,
	int3);


__device__ inline int find_or_alloc_contact_slot(
	const int,
	const int,
	const int,
	const int* __restrict__,
	int* __restrict__);


__global__ void cleanup_separated_sphere_contacts_PSM(
	const sphere* __restrict__,
	radixdata_psm,
	const int,
	const float3,
	const int3);


__global__ void build_radix_cellMap_PSM(
	radixdata_psm);
			
			
__device__ inline int cell_index_PSM(
	int, 
	int,
	int, 
	const int3);
	
	
__global__ void calculate_radix_cellIDs_per_sphere_PSM(
	sphere*,
	radixdata_psm,
	float3,
	int);


__global__ void calculate_radix_cell_offsets_PSM(
	sphere*,
	radixdata_psm,
	int);


__global__ void update_new_bead_indices_PSM(
	radixdata_psm,
	int);



		
# endif  // KERNELS_SCSP_PSM_D3Q19_H
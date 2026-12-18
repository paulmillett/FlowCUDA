
# ifndef CLASS_SCSP_PSM_D3Q19_H
# define CLASS_SCSP_PSM_D3Q19_H

# include "../init/lattice_builders_D3Q19.cuh"
# include "../init/bounding_box_nList_construct_D3Q19.cuh"
# include "../init/stream_index_builder_D3Q19.cuh"
# include "../../IO/write_vtk_output.cuh"
# include "kernels_scsp_psm_D3Q19.cuh"
# include "sphere.h"
# include "radix.h"
# include <cuda.h>
# include <string>

class class_scsp_psm_D3Q19 {
	
private:

	// scalars: 
	int Q;
	int nVoxels;	
	int Nx,Ny,Nz;
	int nSpheres;
	float nu;
	float dt;
	float G;
	float rhoL;
	float rhoV;
	float rhoSphere;
	bool forceFlag;
	float3 Box;
	int3 pbcFlag;
	bool binsFlag;
	radixdata_psm radix;
	contact dem;
		
	// host arrays:
	float* uH;
	float* vH;
	float* wH;
	float* rH;
	float* epsH;
	int* nListH;
	int* streamIndexH;
	int* voxelTypeH;
	sphere* spheresH;
		
	// device arrays:
	float* u;
	float* v;
	float* w;
	float* r;
	float* f1;
	float* f2;
	float* Fx;
	float* Fy;
	float* Fz;
	float* eps;
	int* pID;
	int* streamIndex;
	int* nList;
	sphere* spheres;
		
public:

	class_scsp_psm_D3Q19();
	~class_scsp_psm_D3Q19();
	void allocate();
	void deallocate();
	void allocate_forces();
	void memcopy_host_to_device();	
	void memcopy_device_to_host();
	void create_lattice_box();
	void create_lattice_box_periodic();
	void create_lattice_box_shear();
	void create_lattice_box_slit();
	void create_lattice_box_channel();	
	void stream_index_pull();
	void set_pbcFlag(int,int,int);
	void setNu(float);
	void setU(int,float);
	void setV(int,float);
	void setW(int,float);
	void setR(int,float);
	float getU(int);
	float getV(int);
	float getW(int);
	float getR(int);
	float getTotalParticleVolume();
	void set_sphere_position(int,float,float,float);
	void set_sphere_radius(int,float);
	void set_all_sphere_radii_uniform(float);
	void set_all_sphere_radii_gaussian(float,float);
	void set_all_sphere_radii_gaussian_bidisperse(int,int,float,float,float,float);
	void zero_sphere_forces_velocities(int);
	void zero_all_sphere_forces_velocities();
	void randomize_spheres(float);
	void randomize_spheres_no_overlap(float,float);
	void adjust_fluid_density_inside_spheres();
	float calc_separation_pbc(float3,float3);
	void stepPSM_verlet_shear(float,int,int);
	void stepPSM_verlet_scmp_shear(float,int,int);
	void stepPSM_verlet_scmp_slit(float,int,int);
	void stepPSM_verlet_scsp_slit(float,int,int);
	void stepPSM_verlet_relax_particles(int,int);
	void initial_equilibrium(int,int);
	void map_particles_to_lattice(int,int);
	void map_particles_to_lattice_2(int,int);
	void zero_sphere_forces_torques(int,int);
	void zero_sphere_forces_torques_velocities(int,int);
	void sphere_wall_forces_zdir(int,int);
	void stream_collide_save(int,int);
	void stream_collide_save_forcing(int,int);
	void scmp_Shan_Chen_Forces(int,int);
	void scmp_Shan_Chen_Combined_Forces(int,int);
	void set_boundary_shear_velocity(float,float,int,int);
	void set_boundary_slit_velocity(float,int,int);
	void set_channel_wall_velocity(float,int,int);
	void set_boundary_slit_density(int,int);
	void set_boundary_duct_density(int,int);
	void update_spheres_verlet_1(int,int);
	void update_spheres_verlet_2(int,int);
	void build_cellMap_radix(int,int);
	void radix_sphere_interactions_with_friction(int,int);
	void radix_sphere_interactions_relaxation(int,int);
	void zero_forces(int,int);
	void add_body_force(float,float,float,int,int);	
	void add_body_force_kolmogorov(float,int,int);	
	void vtk_structured_output_ruvw(std::string,int,int,int,int,int);
	void vtk_output_spheres(std::string,int);
	void write_xy_plane_volume_fraction(std::string,int,int);

};

# endif  // CLASS_SCSP_PSM_D3Q19_H